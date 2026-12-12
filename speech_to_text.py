import whisper

SUPPORTED_LANGUAGES = set(whisper.tokenizer.LANGUAGES)
SAMPLE_RATE = whisper.audio.SAMPLE_RATE  # load_audio_file returns this many samples per second (16 kHz)
# On silence/noise Whisper can hallucinate subtitle phrases, so drop segments it thinks are probably not speech
NO_SPEECH_THRESHOLD = 0.6


def load_model(name="small"):
    print("Loading Whisper model...")
    return whisper.load_model(name)


def load_audio_file(path):
    # Decodes any format ffmpeg understands (wav, mp3, m4a, ogg, webm...) into 16 kHz mono float32
    return whisper.load_audio(path)


def transcribe(model, audio, language=None):
    # Return (text, language). If language is None, Whisper detects it
    result = model.transcribe(audio, language=language, fp16=False)
    segments = []
    for s in result["segments"]:  # For every sentence fragment Whisper finds
        if s["no_speech_prob"] < NO_SPEECH_THRESHOLD:
            segments.append(s["text"])
    return "".join(segments).strip(), result["language"]
