# Video Auto-Edit (v1.1)

Локальный конвейер для полуавтоматического монтажа видео в WSL2.
**Edit-by-Text** + **Smart Silence Removal**.

## 🚀 Быстрый старт (WSL2 / Ubuntu)

### 1. Подготовка системы
Убедитесь, что у вас установлены системный Python и FFmpeg:
```bash
sudo apt update
sudo apt install -y python3-venv python3-pip ffmpeg
```

### 2. Установка проекта и библиотек CUDA
Склонируйте проект, создайте виртуальное окружение и установите библиотеки:
```bash
cd ~/projects/video-auto-edit
python3 -m venv .venv
source .venv/bin/activate

# Обновляем pip и ставим зависимости
pip install --upgrade pip
pip install -r requirements.txt

# Установка библиотек для работы CUDA 12 на RTX 3080
pip install torch
pip install --extra-index-url https://pypi.nvidia.com/ nvidia-cublas-cu12 nvidia-cudnn-cu12
```

### 3. Настройка модели (Вручную)
Для ускорения первого запуска модель скачана вручную:
1. Скачать файлы из [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3/tree/main).
2. Положить их в папку: `models/faster-whisper-large-v3/`.

### 4. Обработка видео (Этапы 1 и 2)

1.  **Положите видеофайл** в папку `input/`.
2.  **Запустите скрипт**:
    ```bash
    python3 main.py
    ```
3.  **При первом запуске** скрипт проверит доступность GPU и загрузит модель из локальной папки.

---

## 📁 Структура проекта
*   `input/` — исходные видео.
*   `output/` — результат.
*   `temp/` — временные файлы (аудио и транскрипты).
*   `models/` — файлы предобученной модели Whisper.
*   `.venv/` — виртуальное окружение Python.

## 🛠 Технологии
*   **Python 3.10+** (WSL2) + **Faster-Whisper** (large-v3).
*   **NVIDIA CUDA 12 support** (для RTX 3080).
*   **FFmpeg** — извлечение/склейка без потери качества.
