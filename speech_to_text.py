import numpy as np
import whisper

SUPPORTED_LANGUAGES = set(whisper.tokenizer.LANGUAGES)
SAMPLE_RATE = whisper.audio.SAMPLE_RATE  # load_audio_file returns this many samples per second (16 kHz)
# On silence/noise Whisper can hallucinate subtitle phrases, so drop segments it thinks are probably not speech
NO_SPEECH_THRESHOLD = 0.6


def load_model(name: str = "small") -> whisper.Whisper:
    return whisper.load_model(name)


def load_audio_file(path: str) -> np.ndarray:
    # Decodes any format ffmpeg understands (wav, mp3, m4a, ogg, webm...) into 16 kHz mono float32.
    # Raises RuntimeError if ffmpeg cannot decode it
    return whisper.load_audio(path)


def transcribe(model: whisper.Whisper, audio: np.ndarray, language: str | None = None) -> tuple[str, str]:
    """Return (text, language). If language is None, Whisper detects it."""
    result = model.transcribe(audio, language=language, fp16=False)
    # Keep the sentence fragments Whisper thinks are speech
    speech = [s["text"] for s in result["segments"] if s["no_speech_prob"] < NO_SPEECH_THRESHOLD]
    return "".join(speech).strip(), result["language"]
