"""Pooling for the FAISS flows: padding never changes a text's vector."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("sklearn")

from embedding.transformer_pooling import embed_texts  # noqa: E402


class Tokenizer:
    """Maps each word to one token; pads with zeros to the longest text."""

    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        lengths = [min(len(text.split()), max_length) for text in texts]
        width = max(lengths)
        ids = [[index + 1 for index in range(length)] + [0] * (width - length) for length in lengths]
        mask = [[1] * length + [0] * (width - length) for length in lengths]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}


class Model:
    """Token vector = (id, 1); padding tokens get a large vector to expose leaks."""

    def __call__(self, input_ids, attention_mask):
        ids = input_ids.to(torch.float32)
        padded = (attention_mask == 0).to(torch.float32) * 1000
        return {"last_hidden_state": torch.stack((ids + padded, torch.ones_like(ids)), dim=-1)}


@pytest.mark.parametrize("mean_pooling", [True, False])
def test_batch_padding_does_not_change_vectors(mean_pooling):
    alone = embed_texts(Tokenizer(), Model(), ["a b"], mean_pooling)
    batched = embed_texts(Tokenizer(), Model(), ["a b", "a b c d e"], mean_pooling)
    assert batched[0].tolist() == pytest.approx(alone[0].tolist())
    assert float((batched**2).sum(axis=1)[1]) == pytest.approx(1.0)
