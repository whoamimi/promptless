import re
import zlib

import numpy as np
import pytest

from promptless import model


class FakeEncoder:
    """Bag of words: texts that share words are similar, all others are close to 0. No download needed."""

    def encode(self, texts, normalize_embeddings=True):
        x = np.zeros((len(texts), 384))
        for row, text in zip(x, texts):
            for word in re.findall(r"\w+", text.lower()):
                row[zlib.crc32(word.encode()) % 384] += 1
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


@pytest.fixture(autouse=True)
def sandbox(monkeypatch, tmp_path):
    """Every test gets its own data folder and never loads the real model."""
    monkeypatch.setattr(model, "DIR_PATH", tmp_path / "embers")
    monkeypatch.setattr(model, "load_encoder", FakeEncoder)
    return tmp_path
