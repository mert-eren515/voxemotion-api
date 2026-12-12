import pytest
from fakes import FakeEmotionModel, FakeWhisper, make_wav, segment
from fastapi.testclient import TestClient

import api


@pytest.fixture
def wav_bytes():
    return make_wav(seconds=1.0)


@pytest.fixture
def whisper_model():
    return FakeWhisper([segment(" Merhaba"), segment(" dünya.")], language="tr")


@pytest.fixture
def emotion_model():
    return FakeEmotionModel(["生气/angry", "开心/happy", "<unk>"], [0.1, 0.85, 0.05])


@pytest.fixture
def client(monkeypatch, whisper_model, emotion_model):
    # The lifespan (ffmpeg check, model loading) only runs inside "with TestClient(...)", so it is skipped here
    monkeypatch.setattr(api, "models", {"whisper": whisper_model, "audio_emotion": emotion_model})
    return TestClient(api.app)
