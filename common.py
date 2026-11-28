import json
import re
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

QUESTIONS_PATH = DATA_DIR / "questions.json"
RECORDINGS_PATH = RESULTS_DIR / "llm_recordings.json"
EMBEDDINGS_PATH = RESULTS_DIR / "embeddings.npz"

CONDITIONS = ["no_memory", "store_everything", "human"]
CONDITION_LABELS = {
    "no_memory": "No memory",
    "store_everything": "Store everything",
    "human": "Human-inspired",
}


def load_questions():
    with open(QUESTIONS_PATH) as f:
        return json.load(f)


def wording_key(qid, idx):
    return f"{qid}#{idx}"


def all_wordings(questions):
    """Yield (key, qid, wording_index, text) for every wording in the bank."""
    for q in questions:
        for i, text in enumerate(q["wordings"]):
            yield wording_key(q["id"], i), q["id"], i, text


def normalize(text):
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


def is_correct(answer, aliases):
    padded = f" {normalize(answer)} "
    return any(f" {normalize(a)} " in padded for a in aliases)


def load_recordings():
    if not RECORDINGS_PATH.exists():
        return {}
    with open(RECORDINGS_PATH) as f:
        return json.load(f)


def save_recordings(recordings):
    RESULTS_DIR.mkdir(exist_ok=True)
    tmp = RECORDINGS_PATH.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(recordings, f, indent=1)
    tmp.replace(RECORDINGS_PATH)


def load_embeddings():
    """Return ({key: unit vector}, {key: embedding time in seconds})."""
    data = np.load(EMBEDDINGS_PATH)
    keys = [str(k) for k in data["keys"]]
    vecs = {k: v for k, v in zip(keys, data["vectors"])}
    times = {k: float(t) for k, t in zip(keys, data["times"])}
    return vecs, times
