"""Test doubles for the two models, and a WAV generator, so tests need no GPU, model download or audio files."""

import io
import math
import struct
import wave


def make_wav(seconds=1.0, sample_rate=16000):
    """Return the bytes of a mono 16-bit WAV file holding a quiet 440 Hz tone."""
    frames = int(seconds * sample_rate)
    samples = (int(3000 * math.sin(2 * math.pi * 440 * i / sample_rate)) for i in range(frames))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"".join(struct.pack("<h", s) for s in samples))
    return buffer.getvalue()


def segment(text, no_speech_prob=0.1):
    """One entry of Whisper's result["segments"]."""
    return {"text": text, "no_speech_prob": no_speech_prob}


class FakeWhisper:
    """Stands in for a Whisper model: returns fixed segments and records each call."""

    def __init__(self, segments, language="en"):
        self.segments = segments
        self.language = language  # what "detection" returns when no language is given
        self.calls = []

    def transcribe(self, audio, language=None, fp16=True):
        self.calls.append({"audio": audio, "language": language, "fp16": fp16})
        return {"segments": self.segments, "language": language or self.language}


class FakeEmotionModel:
    """Stands in for the funasr emotion model: returns fixed labels and scores and records each call."""

    def __init__(self, labels, scores):
        self.labels = labels
        self.scores = scores
        self.calls = []

    def generate(self, audio, extract_embedding=True):
        self.calls.append({"audio": audio, "extract_embedding": extract_embedding})
        return [{"labels": self.labels, "scores": self.scores}]
