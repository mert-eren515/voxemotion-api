# VoxEmotion API

[![CI](https://github.com/mert-eren515/voxemotion-api/actions/workflows/ci.yml/badge.svg)](https://github.com/mert-eren515/voxemotion-api/actions/workflows/ci.yml)

An HTTP API that takes a speech recording and returns what was said and how it was said: a transcript from
[Whisper](https://github.com/openai/whisper) (`small` model) and an emotion from
[emotion2vec+ base](https://huggingface.co/emotion2vec/emotion2vec_plus_base), both run locally.

## Requirements

- Python 3.14 (the version the pinned packages were tested with)
- [ffmpeg](https://ffmpeg.org) on `PATH`: every upload is decoded with it, and the API refuses to start without it
- An NVIDIA GPU with a driver that supports CUDA 13 is recommended. `requirements.txt` installs the CUDA build of
  torch; without a GPU the models run on the CPU, more slowly.
- About 1.6 GB of disk for the models. They are downloaded on the first start: Whisper `small` (461 MB) to
  `~/.cache/whisper`, emotion2vec+ (1.1 GB) to `~/.cache/huggingface`.

## Setup

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
uvicorn api:app
```

The API listens on http://127.0.0.1:8000. Interactive docs are at http://127.0.0.1:8000/docs.
Starting takes a while, because both models are loaded before the first request is accepted.

## Usage

`POST /analyze` with a `multipart/form-data` body:

| Field      | Required | Description |
|------------|----------|-------------|
| `audio`    | yes      | The recording, in any format ffmpeg reads (wav, mp3, m4a, ogg, webm...) |
| `language` | no       | ISO 639-1 code of the spoken language, such as `tr` or `en`. Left out, Whisper detects it |

```powershell
curl.exe -F "audio=@speech.wav" -F "language=en" http://127.0.0.1:8000/analyze
```

```json
{
  "transcript": "I can't believe you did this again. I am really angry with you right now.",
  "language": "en",
  "emotion": "angry",
  "confidence": 0.8616,
  "scores": {"angry": 0.8616, "neutral": 0.0707, "sad": 0.031, "unknown": 0.0237, "fearful": 0.0046,
             "disgusted": 0.0042, "other": 0.0027, "happy": 0.0014, "surprised": 0.0002}
}
```

`scores` holds every emotion, highest first. `emotion` and `confidence` are the top entry.
Requests are handled one at a time, since they share the models.

### Limits and errors

Errors come back as `{"detail": "..."}`, except the 25 MB limit, which answers in plain text.

| Status | When |
|--------|------|
| 400 | `language` is not a supported ISO 639-1 code |
| 400 | The file could not be decoded as audio |
| 413 | The request is larger than 25 MB (plain-text body `Content Too Large`) |
| 413 | The audio is longer than 10 minutes |
| 422 | No speech was found in the audio, or the `audio` field is missing |

The limits are `MAX_UPLOAD_BYTES` and `MAX_AUDIO_SECONDS` at the top of `api.py`.

## Development

```powershell
pip install -r requirements-dev.txt
pytest
ruff check .
ruff format .
```

The tests replace both models with fakes and generate their audio in code, so they need no GPU, model download
or audio files. ffmpeg must be on `PATH`.

GitHub Actions runs Ruff and the tests on every push and pull request (`.github/workflows/ci.yml`). The runner has
no GPU, so it installs the CPU build of the same torch version.

## Project layout

| Path | What it does |
|------|--------------|
| `api.py` | The FastAPI app: startup checks, model loading, the `/analyze` endpoint |
| `speech_to_text.py` | Whisper: decoding audio, transcribing, dropping segments that are not speech |
| `audio_emotion.py` | emotion2vec+: scoring the emotions in the audio |
| `tests/` | pytest tests |
