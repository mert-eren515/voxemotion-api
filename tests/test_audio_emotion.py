import pytest
from fakes import FakeEmotionModel

import audio_emotion


def test_labels_become_english_and_are_sorted_highest_first():
    model = FakeEmotionModel(["生气/angry", "开心/happy", "中立/neutral", "<unk>"], [0.2, 0.5, 0.25, 0.05])

    scores = audio_emotion.classify_audio(model, "audio")

    assert scores == {"happy": 0.5, "neutral": 0.25, "angry": 0.2, "unknown": 0.05}
    assert list(scores) == ["happy", "neutral", "angry", "unknown"]


def test_scores_are_rounded_to_four_decimals():
    model = FakeEmotionModel(["开心/happy", "难过/sad"], [0.123456, 0.876544])

    assert audio_emotion.classify_audio(model, "audio") == {"sad": 0.8765, "happy": 0.1235}


def test_order_comes_from_the_scores_before_rounding():
    model = FakeEmotionModel(["吃惊/surprised", "开心/happy"], [0.00011, 0.00014])

    scores = audio_emotion.classify_audio(model, "audio")

    assert scores == {"happy": 0.0001, "surprised": 0.0001}
    assert list(scores) == ["happy", "surprised"]


def test_equal_scores_keep_the_model_order():
    model = FakeEmotionModel(["中立/neutral", "开心/happy"], [0.5, 0.5])

    assert list(audio_emotion.classify_audio(model, "audio")) == ["neutral", "happy"]


def test_asks_the_model_for_scores_only():
    model = FakeEmotionModel(["开心/happy"], [1.0])

    audio_emotion.classify_audio(model, "audio")

    assert model.calls == [{"audio": "audio", "extract_embedding": False}]


@pytest.mark.parametrize(("cuda", "device"), [(True, "cuda"), (False, "cpu")])
def test_classifier_runs_on_the_gpu_when_there_is_one(monkeypatch, cuda, device):
    created = {}
    monkeypatch.setattr(audio_emotion.torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(audio_emotion, "AutoModel", lambda **kwargs: created.update(kwargs) or "model")

    assert audio_emotion.load_audio_classifier() == "model"
    assert created["model"] == "emotion2vec/emotion2vec_plus_base"
    assert created["hub"] == "hf"
    assert created["device"] == device
