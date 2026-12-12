import numpy as np
import torch
from funasr import AutoModel

MODEL_NAME = "emotion2vec/emotion2vec_plus_base"


def load_audio_classifier() -> AutoModel:
    return AutoModel(
        model=MODEL_NAME,
        hub="hf",  # download from Hugging Face
        device="cuda" if torch.cuda.is_available() else "cpu",
        disable_update=True,  # don't check for a newer funasr on every start
        disable_pbar=True,
        disable_log=True,
    )


def classify_audio(model: AutoModel, audio: np.ndarray) -> dict[str, float]:
    """Return {"angry": 0.86, "neutral": 0.07, ...} for 16 kHz float32 audio, highest score first."""
    result = model.generate(audio, extract_embedding=False)[0]
    # result = {"labels": ["生气/angry", ..., "<unk>"], "scores": [0.86, ...]}
    pairs = sorted(zip(result["labels"], result["scores"], strict=False), key=lambda pair: pair[1], reverse=True)
    return {english_label(label): round(score, 4) for label, score in pairs}


def english_label(label: str) -> str:
    # Labels look like "生气/angry": keep the English part. "<unk>" becomes "unknown"
    return "unknown" if label == "<unk>" else label.split("/")[-1]
