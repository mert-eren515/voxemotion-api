import logging
import os
import re
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from audio_emotion import classify_audio, load_audio_classifier
from speech_to_text import SAMPLE_RATE, SUPPORTED_LANGUAGES, load_audio_file, load_model, transcribe

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # whole request body; larger requests get 413
MAX_AUDIO_SECONDS = 10 * 60  # longer audio gets 413, since one request holds the models until it is done

logger = logging.getLogger("uvicorn.error")  # uvicorn's logger, so messages appear among the server's own lines
models = {}
inference_lock = threading.Lock()  # models are shared, so run one request at a time


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Every upload is decoded by ffmpeg, so fail fast instead of erroring on each request
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg was not found on PATH. Install it (https://ffmpeg.org) and restart the API.")
    # Load the models once at startup instead of on every request
    logger.info("Loading Whisper model...")
    models["whisper"] = load_model()
    logger.info("Loading audio emotion model...")
    models["audio_emotion"] = load_audio_classifier()
    yield


app = FastAPI(title="VoxEmotion", lifespan=lifespan)


def audio_suffix(filename: str | None) -> str:
    # Keep a plain extension such as ".mp3" and fall back to ".wav" for anything else. On Windows a name
    # like "a.wav:x" would write to a hidden NTFS stream, and deleting the stream would leave the file behind.
    suffix = os.path.splitext(filename or "")[1]
    return suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,10}", suffix) else ".wav"


class AnalyzeResponse(BaseModel):
    transcript: str
    language: str = Field(description="ISO 639-1 code: the one sent, or the one Whisper detected")
    emotion: str = Field(description="The emotion with the highest score")
    confidence: float = Field(description="The score of that emotion, between 0 and 1")
    scores: dict[str, float] = Field(description="The score of every emotion, highest first")


@app.post("/analyze", max_body_size=MAX_UPLOAD_BYTES)
def analyze(
    audio: Annotated[UploadFile, File()],
    language: Annotated[str | None, Form()] = None,
) -> AnalyzeResponse:
    if language:
        language = language.strip().lower()
        if language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                400, f"Unsupported language code: '{language}'. Use an ISO 639-1 code such as 'tr' or 'en'."
            )
    else:
        language = None  # let Whisper detect it

    # ffmpeg needs a file on disk; keep the original extension so it can guess the format
    tmp = tempfile.NamedTemporaryFile(suffix=audio_suffix(audio.filename), delete=False)
    try:
        with tmp:
            shutil.copyfileobj(audio.file, tmp)  # in chunks, so a large upload is not held in memory at once
        try:
            samples = load_audio_file(tmp.name)
        except RuntimeError:
            raise HTTPException(400, "Could not decode the audio file.") from None
        if len(samples) > MAX_AUDIO_SECONDS * SAMPLE_RATE:
            raise HTTPException(413, f"Audio is longer than the limit of {MAX_AUDIO_SECONDS // 60:g} minutes.")
        with inference_lock:
            transcript, language = transcribe(models["whisper"], samples, language)
            if not transcript:
                raise HTTPException(422, "No speech detected in the audio.")
            scores = classify_audio(models["audio_emotion"], samples)
    finally:
        os.remove(tmp.name)

    emotion = next(iter(scores))  # scores is sorted highest first, so the first key is the top emotion
    return AnalyzeResponse(
        transcript=transcript,
        language=language,
        emotion=emotion,
        confidence=scores[emotion],
        scores=scores,
    )
