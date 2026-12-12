import numpy as np
import pytest
from fakes import FakeWhisper, make_wav, segment

import speech_to_text


def test_keeps_only_segments_that_are_probably_speech():
    model = FakeWhisper([segment(" Hello", 0.1), segment(" [music]", 0.9), segment(" world.", 0.59)])

    assert speech_to_text.transcribe(model, "audio") == ("Hello world.", "en")


def test_segment_at_the_threshold_is_dropped():
    model = FakeWhisper([segment(" Hello", 0.6)])

    assert speech_to_text.transcribe(model, "audio") == ("", "en")


def test_passes_the_language_on_and_runs_in_fp32():
    model = FakeWhisper([segment(" Merhaba")])

    assert speech_to_text.transcribe(model, "audio", language="tr") == ("Merhaba", "tr")
    assert model.calls == [{"audio": "audio", "language": "tr", "fp16": False}]


def test_supported_languages_are_iso_codes():
    assert {"tr", "en"} <= speech_to_text.SUPPORTED_LANGUAGES
    assert "turkish" not in speech_to_text.SUPPORTED_LANGUAGES


def test_load_audio_file_decodes_to_16khz_mono_float32(tmp_path):
    path = tmp_path / "tone.wav"
    path.write_bytes(make_wav(seconds=1.0, sample_rate=44100))

    audio = speech_to_text.load_audio_file(str(path))

    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert len(audio) == pytest.approx(16000, abs=160)


def test_load_audio_file_raises_on_data_that_is_not_audio(tmp_path):
    path = tmp_path / "broken.wav"
    path.write_bytes(b"not audio")

    with pytest.raises(RuntimeError):
        speech_to_text.load_audio_file(str(path))


def test_load_model_uses_the_small_model_by_default(monkeypatch):
    monkeypatch.setattr(speech_to_text.whisper, "load_model", lambda name: f"model:{name}")

    assert speech_to_text.load_model() == "model:small"
