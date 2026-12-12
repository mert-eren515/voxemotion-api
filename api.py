import os
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from audio_emotion import classify_audio, load_audio_classifier
from speech_to_text import SUPPORTED_LANGUAGES, load_audio_file, load_model, transcribe

models = {}
inference_lock = threading.Lock()  # models are shared, so run one request at a time


@asynccontextmanager
async def lifespan(app):
    # Every upload is decoded by ffmpeg, so fail fast instead of erroring on each request
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg was not found on PATH. Install it (https://ffmpeg.org) and restart the API.")
    # Load the models once at startup instead of on every request
    models["whisper"] = load_model()
    models["audio_emotion"] = load_audio_classifier()
    yield


app = FastAPI(title="VoxEmotion", lifespan=lifespan)


@app.post("/analyze")
def analyze(audio: UploadFile = File(...), language: str | None = Form(None)):
    if language:
        language = language.strip().lower()
        if language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                400, f"Unsupported language code: '{language}'. Use an ISO 639-1 code such as 'tr' or 'en'."
            )
    else:
        language = None  # let Whisper detect it

    # ffmpeg needs a file on disk; keep the original extension so it can guess the format
    suffix = os.path.splitext(audio.filename or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio.file.read())
    try:
        try:
            samples = load_audio_file(tmp.name)
        except RuntimeError:
            raise HTTPException(400, "Could not decode the audio file.")
        with inference_lock:
            transcript, language = transcribe(models["whisper"], samples, language)
            if not transcript:
                raise HTTPException(422, "No speech detected in the audio.")
            scores = classify_audio(models["audio_emotion"], samples)
    finally:
        os.remove(tmp.name)

    emotion = list(scores)[0]  # scores is sorted highest first, so the first key is the top emotion
    return {
        "transcript": transcript,
        "language": language,
        "emotion": emotion,
        "confidence": scores[emotion],
        "scores": scores,
    }
