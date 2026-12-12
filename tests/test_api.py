import tempfile

import numpy as np
import pytest
from fakes import segment
from fastapi.testclient import TestClient

import api


def post_audio(client, data, filename="speech.wav", language=None):
    form = {} if language is None else {"language": language}
    return client.post("/analyze", files={"audio": (filename, data, "audio/wav")}, data=form)


def test_returns_transcript_language_and_emotion(client, wav_bytes, whisper_model):
    response = post_audio(client, wav_bytes)

    assert response.status_code == 200
    assert response.json() == {
        "transcript": "Merhaba dünya.",
        "language": "tr",
        "emotion": "happy",
        "confidence": 0.85,
        "scores": {"happy": 0.85, "angry": 0.1, "unknown": 0.05},
    }
    assert list(response.json()["scores"]) == ["happy", "angry", "unknown"]  # highest first
    assert whisper_model.calls[0]["language"] is None  # no language given, so Whisper detects it


def test_both_models_get_the_decoded_16khz_audio(client, wav_bytes, whisper_model, emotion_model):
    post_audio(client, wav_bytes)

    audio = whisper_model.calls[0]["audio"]
    assert audio.dtype == np.float32
    assert len(audio) == pytest.approx(16000, abs=160)
    assert emotion_model.calls[0]["audio"] is audio


@pytest.mark.parametrize(("given", "used"), [("tr", "tr"), (" EN ", "en")])
def test_language_is_trimmed_and_lowercased(client, wav_bytes, whisper_model, given, used):
    response = post_audio(client, wav_bytes, language=given)

    assert response.status_code == 200
    assert response.json()["language"] == used
    assert whisper_model.calls[0]["language"] == used


def test_empty_language_lets_whisper_detect_it(client, wav_bytes, whisper_model):
    response = post_audio(client, wav_bytes, language="")

    assert response.status_code == 200
    assert whisper_model.calls[0]["language"] is None


@pytest.mark.parametrize("language", ["xx", "turkish"])
def test_unsupported_language_is_rejected(client, wav_bytes, whisper_model, language):
    response = post_audio(client, wav_bytes, language=language)

    expected = f"Unsupported language code: '{language}'. Use an ISO 639-1 code such as 'tr' or 'en'."
    assert response.status_code == 400
    assert response.json() == {"detail": expected}
    assert whisper_model.calls == []


def test_data_that_is_not_audio_is_rejected(client, whisper_model):
    response = post_audio(client, b"this is not audio")

    assert response.status_code == 400
    assert response.json() == {"detail": "Could not decode the audio file."}
    assert whisper_model.calls == []


def test_audio_without_speech_is_rejected(client, wav_bytes, whisper_model, emotion_model):
    whisper_model.segments = [segment(" Altyazı M.K.", no_speech_prob=0.9)]

    response = post_audio(client, wav_bytes)

    assert response.status_code == 422
    assert response.json() == {"detail": "No speech detected in the audio."}
    assert emotion_model.calls == []


def test_missing_audio_is_a_validation_error(client):
    response = client.post("/analyze", data={"language": "tr"})

    assert response.status_code == 422


def test_file_name_without_extension_is_still_decoded(client, wav_bytes):
    assert post_audio(client, wav_bytes, filename="recording").status_code == 200


@pytest.mark.parametrize(("case", "status"), [("ok", 200), ("not_audio", 400), ("no_speech", 422)])
def test_temporary_file_is_always_removed(client, wav_bytes, whisper_model, monkeypatch, tmp_path, case, status):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    if case == "no_speech":
        whisper_model.segments = []

    response = post_audio(client, b"not audio" if case == "not_audio" else wav_bytes)

    assert response.status_code == status
    assert list(tmp_path.iterdir()) == []


def test_upload_over_25_mb_is_rejected(client, whisper_model):
    response = post_audio(client, b"\0" * (25 * 1024 * 1024 + 1))

    assert response.status_code == 413
    assert whisper_model.calls == []


def test_upload_under_25_mb_gets_past_the_size_limit(client):
    response = post_audio(client, b"\0" * (24 * 1024 * 1024))

    # Rejected for not being audio, so the size limit let it through
    assert response.status_code == 400
    assert response.json() == {"detail": "Could not decode the audio file."}


def test_audio_longer_than_the_limit_is_rejected(client, wav_bytes, whisper_model, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MAX_AUDIO_SECONDS", 0.5)  # the test audio is 1 second long
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    response = post_audio(client, wav_bytes)

    assert response.status_code == 413
    assert response.json()["detail"].startswith("Audio is longer than")
    assert whisper_model.calls == []
    assert list(tmp_path.iterdir()) == []


def test_the_limits_are_25_mb_and_10_minutes():
    assert api.MAX_UPLOAD_BYTES == 25 * 1024 * 1024
    assert api.MAX_AUDIO_SECONDS == 10 * 60


def test_odd_file_name_does_not_leave_files_behind(client, wav_bytes, monkeypatch, tmp_path):
    # On Windows "x.wav:stream" names an NTFS alternate data stream; deleting the stream would keep the file
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    response = post_audio(client, wav_bytes, filename="speech.wav:stream")

    assert response.status_code == 200
    assert list(tmp_path.iterdir()) == []


def test_temporary_file_is_removed_when_saving_the_upload_fails(client, wav_bytes, monkeypatch, tmp_path):
    def disk_full(source, target, *args):
        target.write(b"partial")
        raise OSError("No space left on device")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(api.shutil, "copyfileobj", disk_full)

    with pytest.raises(OSError, match="No space left"):
        post_audio(client, wav_bytes)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("filename", "suffix"),
    [
        ("speech.mp3", ".mp3"),
        ("Voice.M4A", ".M4A"),
        ("clip.webm", ".webm"),
        ("recording", ".wav"),
        ("", ".wav"),
        (None, ".wav"),
        ("speech.wav:stream", ".wav"),
        ("bad.w a v", ".wav"),
        ("long.abcdefghijk", ".wav"),
    ],
)
def test_audio_suffix_keeps_only_plain_extensions(filename, suffix):
    assert api.audio_suffix(filename) == suffix


def test_startup_fails_without_ffmpeg(monkeypatch):
    monkeypatch.setattr(api.shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="ffmpeg was not found"), TestClient(api.app):
        pass


def test_startup_loads_both_models_once(monkeypatch, caplog):
    monkeypatch.setattr(api, "models", {})
    monkeypatch.setattr(api, "load_model", lambda: "whisper-model")
    monkeypatch.setattr(api, "load_audio_classifier", lambda: "emotion-model")
    caplog.set_level("INFO")

    with TestClient(api.app):
        assert api.models == {"whisper": "whisper-model", "audio_emotion": "emotion-model"}
    assert "Loading Whisper model..." in caplog.messages
    assert "Loading audio emotion model..." in caplog.messages
