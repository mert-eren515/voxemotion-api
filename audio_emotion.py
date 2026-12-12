import torch
from funasr import AutoModel

MODEL_NAME = "emotion2vec/emotion2vec_plus_base"


def load_audio_classifier():
    print("Loading audio emotion model...")
    return AutoModel(
        model=MODEL_NAME,
        hub="hf",  # download from Hugging Face
        device="cuda" if torch.cuda.is_available() else "cpu",
        disable_update=True,  # don't check for a newer funasr on every start
        disable_pbar=True,
        disable_log=True,
    )


def classify_audio(model, audio):
    # Return {"angry": 1.0, "happy": 0.0, ...} for 16 kHz float32 audio, highest score first
    result = model.generate(audio, extract_embedding=False)[0]
    # result = {"labels": ["生气/angry", ..., "<unk>"], "scores": [1.0, ...]}
    pairs = []
    for label, score in zip(result["labels"], result["scores"]):
        # Labels look like "生气/angry": keep the English part, "<unk>" becomes "unknown"
        label = "unknown" if label == "<unk>" else label.split("/")[-1]
        pairs.append((label, score))
    pairs = sorted(pairs, key=lambda p: p[1], reverse=True)
    scores = {}
    for label, score in pairs:
        scores[label] = round(score, 4)
    return scores
