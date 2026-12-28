"""

    model.py
"""

import inspect
import json
import re
from collections import namedtuple
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Literal

import numpy as np
from platformdirs import user_data_path

# Embers are saved in the user's data folder, because an installed package may be read-only.
DIR_PATH = user_data_path("promptless", appauthor=False)
BUNDLED = files("promptless") / "agents"

MODEL_CARD = "sentence-transformers/all-MiniLM-L6-v2"

# Unrelated text scores about 0 to 0.15 against any phrase set, so a message must be at
# least this similar to the target phrases, on average, before it can be flagged.
MIN_SIMILARITY = 0.2
# Spreads the scores between 0 and 1. It does not change predict() or the ranking.
SHARPNESS = 10.0

State = namedtuple("State", ["text", "x"])


@lru_cache(maxsize=1)
def load_encoder():
    """Loads the sentence model on first use, and once only. Importing it takes seconds, so nothing else should."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_CARD)


def encode(texts) -> np.ndarray:
    """Unit-length embeddings, one row per text, so that a dot product is the cosine similarity."""
    return np.asarray(load_encoder().encode(list(texts), normalize_embeddings=True))


@dataclass(slots=True)
class Observation:
    """Past inputs with their scores. They are recorded and compared; they do not change predictions."""
    states: list = field(default_factory=list)

    def add(self, state, target_score, contrast_score, cat: Literal["pos", "neg"]):
        self.states.append(
            {
                "state": state,
                "target": target_score,
                "contrast": contrast_score,
                "cat": cat,
            }
        )

    def predict(self, emb):
        """Similarity of `emb` to every recorded input by group, and the closest group as `vote` (None without records)."""
        pred, vote = {}, None
        for cat in ("neg", "pos"):
            recorded = [s["state"].x for s in self.states if s["cat"] == cat]
            if recorded:
                pred[cat] = np.vstack(recorded) @ np.ravel(emb)
                mean = float(pred[cat].mean())
                if vote is None or mean > vote[1]:
                    vote = (cat, mean)
        pred["vote"] = vote
        return pred


class Ember:
    """Boolean flagger that compares a message with target phrases and contrast phrases."""

    def __init__(self, name: str, pos: list[str], neg: list[str], min_similarity: float = MIN_SIMILARITY):
        """
        Encode the target and contrast phrases.

        Args:
            name (str): Name the instance is saved under.
            pos (list[str]): Target phrases, which the flagger looks for.
            neg (list[str]): Contrast phrases, which it should not fire on.
            min_similarity (float): Lowest mean similarity to the target phrases that can be flagged.
        """
        if not pos or not neg:
            raise ValueError("Give at least one target phrase and one contrast phrase.")
        ember_path(name)  # reject a name that cannot be saved before doing any work
        self.name = name
        self.min_similarity = min_similarity
        self.pos = State(text=list(pos), x=encode(pos))
        self.neg = State(text=list(neg), x=encode(neg))
        self.observation = Observation()

    @property
    def model(self):
        """The sentence model, shared by every instance."""
        return load_encoder()

    @property
    def filename(self) -> Path:
        """Path filename where the instance will be saved."""
        return ember_path(self.name)

    def score(self, pos_similarity: float, neg_similarity: float) -> float:
        """
        Target score from 0 to 1. It is above 0.5 only when the input is closer to the
        target than to the contrast, and similar enough to the target to mean anything.
        """
        margin = min(pos_similarity - neg_similarity, pos_similarity - self.min_similarity)
        return float(1 / (1 + np.exp(-SHARPNESS * margin)))

    def _target_score(self, x: np.ndarray) -> float:
        return self.score(float((self.pos.x @ x).mean()), float((self.neg.x @ x).mean()))

    def predict_proba(self, inputs: str, add_observe: bool = False) -> np.ndarray:
        """
        Score the input. The scores add up to 1, but they are not calibrated probabilities.

        Args:
            inputs (str): The input text to be analyzed.
            add_observe (bool): Record the input in self.observation.

        Returns:
            np.ndarray: [target, contrast] scores.
        """
        x = encode([inputs])[0]
        target = self._target_score(x)
        if add_observe:
            self.observation.add(State(text=inputs, x=x), target, 1 - target, "pos" if target > 0.5 else "neg")
        return np.array([target, 1 - target])

    def predict(self, inputs: str, add_observe: bool = False) -> bool:
        """True if the input belongs to the target, False otherwise."""
        return bool(self.predict_proba(inputs, add_observe)[0] > 0.5)

    def observe(self, inputs: str) -> dict:
        """Compare the input with the recorded observations."""
        return self.observation.predict(encode([inputs]))

    def _settings(self) -> dict:
        return {"min_similarity": self.min_similarity}

    def save(self) -> Path:
        """Save the phrases, embeddings and observations. The file holds only text and numbers, so loading it cannot run code."""
        states = self.observation.states
        meta = {
            "format": 1,
            "kind": type(self).__name__,
            "name": self.name,
            "encoder": MODEL_CARD,
            "target": self.pos.text,
            "contrast": self.neg.text,
            "settings": self._settings(),
            "observations": [
                {"text": s["state"].text, "target": s["target"], "contrast": s["contrast"], "cat": s["cat"]} for s in states
            ],
        }
        seen = np.vstack([s["state"].x for s in states]) if states else np.empty((0, self.pos.x.shape[1]))
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.filename, meta=np.array(json.dumps(meta)), target=self.pos.x, contrast=self.neg.x, observed=seen)
        print(f"Saved {self.name} to {self.filename}")
        return self.filename

    @staticmethod
    def load(name: str) -> "Ember":
        """Loads a saved instance, or a bundled one such as StopButton if none is saved under that name."""
        path = ember_path(name)
        if path.exists():
            return _read(path)
        bundled = BUNDLED / f"{name.lower()}.json"
        if bundled.is_file():
            data = json.loads(bundled.read_text(encoding="utf-8"))
            return Ember(data["name"], pos=data["target"], neg=data["contrast"])
        raise FileNotFoundError(f"No ember named {name}. File name: {path}")


class LogisticHead(Ember):
    """Ember that scores inputs with a logistic regression fitted on the target and contrast embeddings."""

    def __init__(self, name: str, pos: list[str], neg: list[str], C: float = 1.0):
        """
        Encode the target and contrast phrases and fit the logistic regression on them.

        Args:
            name (str): Name the instance is saved under.
            pos (list[str]): Target phrases, labelled 1.
            neg (list[str]): Contrast phrases, labelled 0.
            C (float): Inverse regularisation strength.
        """
        super().__init__(name, pos, neg)
        from sklearn.linear_model import LogisticRegression

        # scikit-learn 1.10 replaced C with alpha = 1 / C
        has_alpha = "alpha" in inspect.signature(LogisticRegression).parameters
        strength = {"alpha": 1 / C} if has_alpha else {"C": C}
        x = np.vstack([self.pos.x, self.neg.x])
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        head = LogisticRegression(max_iter=1000, **strength).fit(x, y)
        self.coef, self.intercept = head.coef_[0], float(head.intercept_[0])

    def _target_score(self, x: np.ndarray) -> float:
        return float(1 / (1 + np.exp(-(self.coef @ x + self.intercept))))

    def _settings(self) -> dict:
        return {"coef": self.coef.tolist(), "intercept": self.intercept}


KINDS = {"Ember": Ember, "LogisticHead": LogisticHead}


def ember_path(name: str) -> Path:
    """File for an ember. Names are limited so that one cannot point outside the data folder."""
    if not re.fullmatch(r"\w[\w .-]*", name):
        raise ValueError(f"Invalid name {name!r}. Use letters, digits, spaces, '.', '_' or '-'.")
    return DIR_PATH / f"{name.lower()}.npz"


def _read(path: Path) -> Ember:
    """Rebuild a saved ember without loading the sentence model."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        target, contrast, observed = data["target"], data["contrast"], data["observed"]
    if meta["format"] != 1 or meta["kind"] not in KINDS:
        raise ValueError(f"{path} was saved by a different version of promptless.")
    if meta["encoder"] != MODEL_CARD:
        raise ValueError(f"{path} was made with {meta['encoder']}, but this version uses {MODEL_CARD}.")

    ember = object.__new__(KINDS[meta["kind"]])
    ember.name = meta["name"]
    ember.pos = State(text=meta["target"], x=target)
    ember.neg = State(text=meta["contrast"], x=contrast)
    ember.observation = Observation()
    for row, x in zip(meta["observations"], observed):
        ember.observation.add(State(text=row["text"], x=x), row["target"], row["contrast"], row["cat"])
    if meta["kind"] == "LogisticHead":
        ember.min_similarity = MIN_SIMILARITY
        ember.coef = np.array(meta["settings"]["coef"])
        ember.intercept = meta["settings"]["intercept"]
    else:
        ember.min_similarity = meta["settings"]["min_similarity"]
    return ember


def list_embers() -> list[str]:
    """Names of the saved and bundled embers."""
    saved = {path.stem for path in DIR_PATH.glob("*.npz")}
    bundled = {Path(item.name).stem for item in BUNDLED.iterdir() if item.name.endswith(".json")}
    return sorted(saved | bundled)


def add_new_ember(name: str, pos: list[str], neg: list[str]) -> Ember:
    """Creates and saves a new ember. Raises FileExistsError if one is already saved under that name."""
    path = ember_path(name)
    if path.exists():
        raise FileExistsError(f"Cannot set up {name} as it already exists. File name: {path}")
    ember = Ember(name, pos, neg)
    ember.save()
    return ember


def remove_ember(name: str) -> None:
    """Removes a saved ember."""
    path = ember_path(name)
    if not path.exists():
        raise FileNotFoundError(f"No saved ember named {name}. File name: {path}")
    path.unlink()
    print(f"Deleted ember {name}")
