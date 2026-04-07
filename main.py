import os
import json
import subprocess
import torch
import shutil
from faster_whisper import WhisperModel
from tqdm import tqdm

# --- КОНФИГУРАЦИЯ ---
INPUT_DIR = "input"
OUTPUT_DIR = "output"
TEMP_DIR = "temp"
TEMP_AUDIO_DIR = os.path.join(TEMP_DIR, "audio")
TEMP_TEXT_DIR = os.path.join(TEMP_DIR, "text")
MODEL_PATH = "models/faster-whisper-large-v3"

for d in [INPUT_DIR, OUTPUT_DIR, TEMP_AUDIO_DIR, TEMP_TEXT_DIR]:
    os.makedirs(d, exist_ok=True)

def find_video():
    supported = ('.mp4', '.mkv', '.mov', '.avi', '.ts')
    videos = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(supported)]
    if not videos:
        print("❌ Видео не найдено в папке input/")
        return None
    return os.path.join(INPUT_DIR, videos[0])

def extract_audio(video_path, output_wav):
    print(f"🎬 [1/4] Извлечение аудио...")
    if os.path.exists(output_wav): return True
    cmd = ['ffmpeg', '-i', video_path, '-vn', '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '2', output_wav, '-y', '-loglevel', 'error']
    subprocess.run(cmd, check=True)
    return True

def transcribe_audio(audio_path):
    print(f"🎙️ [2/4] Транскрибация (Whisper GPU)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperModel(MODEL_PATH, device=device, compute_type="float16")
    segments, info = model.transcribe(audio_path, beam_size=5, word_timestamps=True)
    
    data, edit_lines = [], []
    for i, segment in enumerate(tqdm(segments, desc="Обработка речи")):
        seg_id = f"{i+1:03d}"
        data.append({
            "id": seg_id, "start": segment.start, "end": segment.end, "text": segment.text.strip()
        })
        edit_lines.append(f"ID: {seg_id} | [{segment.start:.2f} - {segment.end:.2f}] | {segment.text.strip()}")

    transcript_path = os.path.join(TEMP_TEXT_DIR, "transcript.json")
    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    edit_me_path = os.path.join(TEMP_TEXT_DIR, "edit_me.txt")
    with open(edit_me_path, "w", encoding="utf-8") as f:
        f.write("\n".join(edit_lines))
    return edit_me_path

def render_expert(video_path, kept_ids):
    print("🏗️ [3/4] Сборка видео (Expert Edit + Soft Audio)...")
    transcript_path = os.path.join(TEMP_TEXT_DIR, "transcript.json")
    
    with open(transcript_path, "r", encoding="utf-8") as f:
        all_segments = json.load(f)
    
    id_map = {seg["id"]: seg for seg in all_segments}
    final_intervals = []
    for kid in kept_ids:
        if kid in id_map:
            final_intervals.append(id_map[kid])

    if not final_intervals:
        print("❌ Нет сегментов для склейки!")
        return

    # Подготовка видео-фрагментов (без перекодировки)
    # Мы будем использовать concat demuxer для видео, но обработаем аудио отдельно
    concat_list = os.path.join(TEMP_DIR, "concat_v.txt")
    with open(concat_list, "w") as f:
        for seg in final_intervals:
            f.write(f"file '{os.path.abspath(video_path)}'\n")
            f.write(f"inpoint {seg['start']:.3f}\n")
            f.write(f"outpoint {seg['end']:.3f}\n")

    # Обработка АУДИО с фейдами (Soft Transitions)
    print("🎵 Обработка аудио-стыков...")
    audio_segments_dir = os.path.join(TEMP_AUDIO_DIR, "segments")
    os.makedirs(audio_segments_dir, exist_ok=True)
    
    audio_concat_list = os.path.join(TEMP_DIR, "concat_a.txt")
    with open(audio_concat_list, "w") as f:
        for i, seg in enumerate(final_intervals):
            seg_file = os.path.join(audio_segments_dir, f"seg_{i:04d}.wav")
            # Вырезаем аудио и накладываем микро-фейды (0.05с)
            dur = seg['end'] - seg['start']
            fade_dur = 0.05
            cmd = [
                'ffmpeg', '-ss', f"{seg['start']:.3f}", '-t', f"{dur:.3f}", 
                '-i', video_path, '-vn',
                '-af', f'afade=t=in:ss=0:d={fade_dur},afade=t=out:st={dur-fade_dur:.3f}:d={fade_dur}',
                '-y', '-loglevel', 'error', seg_file
            ]
            subprocess.run(cmd, check=True)
            f.write(f"file '{os.path.abspath(seg_file)}'\n")

    # Склеиваем аудио
    temp_audio = os.path.join(TEMP_AUDIO_DIR, "final_audio.wav")
    subprocess.run(['ffmpeg', '-f', 'concat', '-safe', '0', '-i', audio_concat_list, '-y', '-loglevel', 'error', temp_audio], check=True)

    # Финальная сборка: Видео-копия + Новое Аудио
    output = os.path.join(OUTPUT_DIR, "final_expert_edit.mp4")
    
    # Склеиваем видео потоки (без перекодировки)
    temp_video = os.path.join(TEMP_DIR, "temp_video_only.mp4")
    subprocess.run(['ffmpeg', '-f', 'concat', '-safe', '0', '-i', concat_list, '-an', '-c:v', 'copy', '-y', '-loglevel', 'error', temp_video], check=True)

    # Объединяем видео и аудио
    print("🎬 Финальное сведение...")
    cmd = [
        'ffmpeg', '-i', temp_video, '-i', temp_audio,
        '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
        '-y', '-loglevel', 'error', output
    ]
    subprocess.run(cmd, check=True)
    
    print(f"✨ ГОТОВО! Видео сохранено в: {output}")

def main():
    video_path = find_video()
    if not video_path: return

    audio_wav = os.path.join(TEMP_AUDIO_DIR, "original.wav")
    extract_audio(video_path, audio_wav)
    
    edit_me_file = os.path.join(TEMP_TEXT_DIR, "edit_me.txt")
    
    if not os.path.exists(edit_me_file):
        transcribe_audio(audio_wav)
    
    print(f"\n📝 Текст готов: {edit_me_file}")
    print("👉 Открой его, УДАЛИ ЛИШНИЕ СТРОКИ и сохрани.")
    input("Нажми Enter, когда закончишь редактирование...")

    # Читаем оставшиеся ID
    with open(edit_me_file, "r", encoding="utf-8") as f:
        kept_ids = []
        for line in f:
            if line.startswith("ID: "):
                try:
                    kid = line.split("|")[0].split(":")[1].strip()
                    kept_ids.append(kid)
                except: continue
    
    render_expert(video_path, kept_ids)

if __name__ == "__main__":
    main()
