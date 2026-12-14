import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .data import CACHE, CSV_SHA256

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CE_MODEL = "cross-encoder/ms-marco-TinyBERT-L2-v2"
CE_REV = "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"
DENSE_LENGTH = 96
CE_LENGTH = 512


class Encoder:
    def __init__(self, *, cross=False):
        self.cross = cross
        name, revision = (CE_MODEL, CE_REV) if cross else (DENSE_MODEL, DENSE_REV)
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        factory = AutoModelForSequenceClassification if cross else AutoModel
        self.model = factory.from_pretrained(name, revision=revision).eval()

    @torch.inference_mode()
    def _infer(self, texts, query=None, batch_size=48, *, max_length):
        if self.cross != (query is not None):
            raise ValueError("Use score() with the cross-encoder and encode() with the bi-encoder.")
        batches = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            if self.cross:
                inputs = self.tokenizer([query] * len(batch), batch, padding=True,
                                        truncation=True, max_length=max_length, return_tensors="pt")
            else:
                inputs = self.tokenizer(batch, padding=True, truncation=True,
                                        max_length=max_length, return_tensors="pt")
            output = self.model(**inputs)
            if self.cross:
                values = output.logits[:, 0]
            else:
                mask = inputs.attention_mask.unsqueeze(-1)
                pooled = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
                values = torch.nn.functional.normalize(pooled, dim=1)
            batches.append(values.float().numpy())
        return np.concatenate(batches)

    def encode(self, texts):
        return self._infer(texts, max_length=DENSE_LENGTH)

    def score(self, query, candidates, movies, *, max_length=CE_LENGTH):
        if not 4 <= max_length <= self.model.config.max_position_embeddings:
            raise ValueError(f"Unsupported pair length: {max_length}")
        if not candidates:
            return {}
        scores = self._infer([movies[i].text() for i in candidates], query=query, max_length=max_length)
        return dict(zip(candidates, scores.tolist()))


def movie_vectors(movies, encoder, rebuild=False):
    path = CACHE / f"movies-v1-{CSV_SHA256[:12]}-{DENSE_REV[:12]}-{DENSE_LENGTH}.npy"
    if path.exists() and not rebuild:
        return np.load(path)
    vectors = encoder.encode([movie.text() for movie in movies])
    CACHE.mkdir(exist_ok=True)
    np.save(path, vectors)
    return vectors
