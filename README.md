> [!WARNING]
> **Проект больше не развивается.** Распознавание речи с разделением по говорящим и субтитры теперь в **[Speech Studio](https://github.com/timoncool/speech-studio)**. Там собраны новейшие ИИ-технологии: озвучка текста на Higgs Audio v3, Fish Audio Drama 3, Qwen3-TTS и Supertonic 3, клонирование голоса, голос по описанию, аудиокниги и подкасты, распознавание речи с разделением по говорящим на Parakeet, Nemotron и CrisperWhisper, голосовой разговор с ИИ-агентом. Бесплатно и офлайн, на Windows, macOS и Linux.

<div align="center">

# VibeVoice ASR Portable

**Портативное распознавание речи для Windows — Microsoft VibeVoice, установка в один клик, 100% офлайн.**

[![Stars](https://img.shields.io/github/stars/timoncool/VibeVoice_ASR_portable_ru?style=flat-square)](https://github.com/timoncool/VibeVoice_ASR_portable_ru/stargazers)
[![License](https://img.shields.io/github/license/timoncool/VibeVoice_ASR_portable_ru?style=flat-square)](LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/timoncool/VibeVoice_ASR_portable_ru?style=flat-square)](https://github.com/timoncool/VibeVoice_ASR_portable_ru/commits)
[![Downloads](https://img.shields.io/github/downloads/timoncool/VibeVoice_ASR_portable_ru/total?style=flat-square)](https://github.com/timoncool/VibeVoice_ASR_portable_ru/releases)

![Интерфейс VibeVoice ASR](assets/screenshot.png)

</div>

VibeVoice ASR — современная модель распознавания речи от Microsoft, которая преобразует аудио в текст с высокой точностью и поддержкой диаризации спикеров. Полная русификация интерфейса.

## Возможности

- Распознавание речи в текст с высокой точностью
- Диаризация спикеров (определение кто говорит)
- Временные метки для каждого сегмента речи
- Эмуляция 4-bit квантизации для экономии видеопамяти
- Полностью русскоязычный интерфейс
- Тёмная тема интерфейса
- Автоматическое открытие в браузере
- Портативность — все файлы в одной папке
- Поддержка множества аудио и видео форматов через FFmpeg
- Ускоренная загрузка моделей через HuggingFace Xet

## Системные требования

- Windows 10/11 (64-bit)
- NVIDIA GPU с поддержкой CUDA (рекомендуется 8GB+ VRAM)
- Или CPU (медленнее, но работает)
- 16GB+ RAM
- 10GB свободного места на диске

### Рекомендуемые видеокарты

| Серия | CUDA версия | Flash Attention 2 |
|-------|-------------|-------------------|
| GTX 10xx (Pascal) | CUDA 11.8 | Нет |
| RTX 20xx (Turing) | CUDA 11.8 | Нет |
| RTX 30xx (Ampere) | CUDA 12.6 | Да |
| RTX 40xx (Ada Lovelace) | CUDA 12.8 | Да |
| RTX 50xx (Blackwell) | CUDA 12.8 | Да |

## Установка

### Быстрая установка (рекомендуется)

1. Скачайте архив `VibeVoice_ASR_portable_ru_installer.zip` из [релизов](https://github.com/timoncool/VibeVoice_ASR_portable_ru/releases)
2. Распакуйте в любую папку (например `D:\VibeVoice`)
3. Запустите `install.bat`
4. Выберите вашу видеокарту из списка
5. Дождитесь завершения установки

### Установка из исходников

1. Клонируйте репозиторий: `git clone https://github.com/timoncool/VibeVoice_ASR_portable_ru.git`
2. Запустите `install.bat`
3. Выберите вашу видеокарту из списка
4. Дождитесь завершения установки

Установщик автоматически скачает и настроит:
- Python 3.12.8 (портативный)
- PyTorch с поддержкой CUDA
- FFmpeg (портативный)
- Все необходимые зависимости
- Flash Attention 2 (для RTX 30xx/40xx/50xx)
- HuggingFace Xet для быстрой загрузки моделей

## Запуск

1. Запустите `run.bat`
2. Приложение автоматически откроется в браузере
3. Выберите модель и нажмите "Загрузить модель"
4. Загрузите аудио файл или запишите с микрофона
5. Нажмите "Распознать речь"

## Модели

### Полная модель (microsoft/VibeVoice-ASR)
- Лучшее качество распознавания
- Требует ~8GB VRAM
- Рекомендуется для RTX 30xx и выше

### 4-bit модель (scerz/VibeVoice-ASR-4bit)
- Экономит видеопамять (~4GB VRAM)
- Немного медленнее
- Подходит для видеокарт с меньшим объемом памяти

## Поддерживаемые форматы

Благодаря встроенному FFmpeg поддерживаются все популярные форматы:

**Аудио:** MP3, WAV, FLAC, OGG, M4A, AAC, WMA, AIFF, и другие

**Видео:** MP4, MKV, AVI, MOV, WebM, и другие (извлекается аудио дорожка)

## Структура папок

```
VibeVoice_ASR_portable_ru/
├── app.py              # Основное приложение
├── install.bat         # Установщик
├── run.bat             # Запуск приложения
├── requirements.txt    # Зависимости Python
├── vibevoice/          # Модули VibeVoice ASR
├── python/             # Портативный Python (создается при установке)
├── ffmpeg/             # Портативный FFmpeg (создается при установке)
├── models/             # Кэш моделей HuggingFace
├── output/             # Выходные файлы
├── temp/               # Временные файлы
└── cache/              # Кэш приложения
```

## Изоляция

Приложение полностью изолировано и не создает файлы за пределами своей папки:
- Все временные файлы в `temp/`
- Все модели в `models/`
- Все кэши в `cache/`
- Системные переменные окружения не изменяются

## Решение проблем

### Ошибка "CUDA out of memory"
- Используйте 4-bit модель
- Закройте другие приложения, использующие GPU
- Уменьшите параметр "Максимум токенов"

### Модель загружается медленно
- При первом запуске модель скачивается (~5GB)
- Последующие запуски будут быстрее (модель кэшируется)

### FFmpeg не найден
- Запустите `install.bat` повторно
- Или скачайте FFmpeg вручную с https://ffmpeg.org и распакуйте в папку `ffmpeg/`

### Ошибка при распознавании
- Проверьте формат аудио файла
- Попробуйте конвертировать в WAV
- Убедитесь, что аудио содержит речь

**Оригинальная модель:** [Microsoft VibeVoice ASR](https://huggingface.co/microsoft/VibeVoice-ASR)

**4-bit квантизация:** [scerz/VibeVoice-ASR-4bit](https://huggingface.co/scerz/VibeVoice-ASR-4bit)

## Лицензия

Данный проект распространяется под лицензией MIT.
Модель VibeVoice ASR распространяется под лицензией Microsoft.

## Ссылки

- [VibeVoice ASR на HuggingFace](https://huggingface.co/microsoft/VibeVoice-ASR)
- [Репозиторий Microsoft VibeVoice](https://github.com/microsoft/VibeVoice)
- [Телеграм канал Нейро-Софт](https://t.me/neuroport)

## Другие проекты [@timoncool](https://github.com/timoncool)

| Проект | Описание |
|--------|----------|
| [ACE-Step Studio](https://github.com/timoncool/ACE-Step-Studio) | AI-студия музыки — песни, вокал, каверы, клипы |
| [Foundation Music Lab](https://github.com/timoncool/Foundation-Music-Lab) | Генерация музыки + редактор таймлайна |
| [LavaSR](https://github.com/timoncool/LavaSR_portable_ru) | Портативное улучшение аудио |
| [Qwen3-TTS](https://github.com/timoncool/Qwen3-TTS_portable_rus) | Портативный TTS с клонированием голоса |
| [SuperCaption Qwen3-VL](https://github.com/timoncool/SuperCaption_Qwen3-VL) | Портативное описание изображений |
| [VideoSOS](https://github.com/timoncool/videosos) | AI-видеопродакшн в браузере |

## Авторы

- **Nerual Dreming** ([t.me/nerual_dreming](https://t.me/nerual_dreming)) — [neuro-cartel.com](https://neuro-cartel.com) | основатель [ArtGeneration.me](https://artgeneration.me)
- **Нейро-Софт** ([t.me/neuroport](https://t.me/neuroport)) — репаки и портативки нейросетей

## Поддержать автора

Я создаю опенсорс софт и занимаюсь исследованиями в области ИИ. Большая часть всего, что я делаю, находится в открытом доступе. Ваши пожертвования позволяют мне создавать и исследовать больше, не отвлекаясь на поиск еды для продолжения существования =)

<!-- donate:start -->
<p>
<a href="https://app.lava.top/timoncool"><img src=".github/donate/ru-lava-button-0bfddc4f.svg" alt="Из любой страны, в том числе из Китая. Разовый донат · Ежемесячная поддержка. Visa · Mastercard · Apple Pay · PayPal · JCB · Diners Club · Discover · PIX · SEPA · iDEAL / Wero · Bancontact · MB WAY · «Мир» · СБП" width="450"></a>&nbsp;&nbsp;<a href="https://boosty.to/neuro_art"><img src=".github/donate/ru-boosty-button-48d10290.svg" alt="Из России, Беларуси и СНГ. Ежемесячная подписка. Visa / Mastercard из любой страны (USD, EUR) · карты РФ («Мир») · СБП · SberPay" width="370"></a>
</p>
<p>
<a href="DONATE.ru.md"><b>Все способы поддержки с инструкциями</b></a> · <a href="https://timoncool.github.io/YuE2-Studio/donate.html">на сайте</a>
</p>
<!-- donate:end -->

## Star History

<a href="https://github.com/timoncool/VibeVoice_ASR_portable_ru/stargazers">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="docs/stars-dark.svg" />
   <source media="(prefers-color-scheme: light)" srcset="docs/stars-light.svg" />
   <img alt="Star History Chart" src="docs/stars-light.svg" />
 </picture>
</a>
