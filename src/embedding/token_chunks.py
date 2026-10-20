"""Nonoverlapping token chunks with normalized mean aggregation, covering all text."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def encode_token_chunks(
    model: Any, texts: Sequence[str], *, cap: int, batch_size: int, prompt: str = ""
) -> tuple[Any, dict[str, Any]]:
    import numpy as np
    import torch

    model.eval()
    tokenizer = model.tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        backend.no_truncation()
        backend.no_padding()
    prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    room = cap - tokenizer.num_special_tokens_to_add(False) - len(prefix)
    if room < 1:
        raise ValueError("chunk size must leave room for content and special tokens")
    chunks, owners, lengths = [], [], []
    for i, text in enumerate(texts):
        if backend is not None:
            from tokenizers import Encoding

            encoded = backend.encode(prompt + text, add_special_tokens=False)
            prefix_encoding = None
            if prompt:
                # Split the already tokenized concatenation. Byte-level tokenizers
                # can merge the prefix's trailing space into the first content token.
                count = sum(end <= len(prompt) for _, end in encoded.offsets)
                if count:
                    prefix_encoding = backend.encode(
                        prompt.rstrip(), add_special_tokens=False
                    )
                    if prefix_encoding.ids != encoded.ids[:count]:
                        raise ValueError(
                            "query prefix cannot be separated at a token boundary"
                        )
                    encoded.truncate(count, stride=0)
                    encoded = (
                        Encoding.merge(encoded.overflowing)
                        if encoded.overflowing
                        else backend.encode("", add_special_tokens=False)
                    )
                room = cap - tokenizer.num_special_tokens_to_add(False) - count
                if room < 1:
                    raise ValueError("query prefix leaves no chunk content space")
            lengths.append(len(encoded.ids))
            encoded.truncate(room, stride=0)
            pieces = [encoded, *encoded.overflowing]
            if sum(len(piece.ids) for piece in pieces) != lengths[-1]:
                raise ValueError(
                    "tokenizer overflow did not preserve every source token"
                )
        else:
            ids = tokenizer(text, add_special_tokens=False, truncation=False)[
                "input_ids"
            ]
            lengths.append(len(ids))
            pieces = [ids[a : a + room] for a in range(0, len(ids), room)] or [[]]
        for piece in pieces:
            if backend is not None:
                content = (
                    Encoding.merge([prefix_encoding, piece])
                    if prefix_encoding is not None
                    else piece
                )
                processed = backend.post_process(content, add_special_tokens=True)
                built = {
                    "input_ids": processed.ids,
                    "attention_mask": processed.attention_mask,
                }
                if "token_type_ids" in tokenizer.model_input_names:
                    built["token_type_ids"] = processed.type_ids
            else:
                built = tokenizer.prepare_for_model(
                    prefix + piece, truncation=False, return_attention_mask=True
                )
            if len(built["input_ids"]) > cap:
                raise ValueError("tokenizer added more special tokens than declared")
            chunks.append(built)
            owners.append(i)
    dimension = (
        model.get_embedding_dimension()
        if hasattr(model, "get_embedding_dimension")
        else model.get_sentence_embedding_dimension()
    )
    sums = np.zeros((len(texts), int(dimension)), dtype="float32")
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]["input_ids"]))
    for a in range(0, len(order), batch_size):
        selected = order[a : a + batch_size]
        features = tokenizer.pad(
            [chunks[i] for i in selected], padding=True, return_tensors="pt"
        )
        features = {k: v.to(model.device) for k, v in features.items()}
        with torch.inference_mode():
            vectors = model(features)["sentence_embedding"].float()
            vectors = torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()
        np.add.at(sums, [owners[i] for i in selected], vectors)
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    if not np.isfinite(sums).all() or (norms == 0).any():
        raise ValueError("chunk averaging produced a zero or nonfinite vector")
    sums /= norms
    stats = {
        "documents": len(texts),
        "chunks": len(chunks),
        "source_tokens": sum(lengths),
        "discarded_tokens": 0,
        "documents_chunked": sum(n > room for n in lengths),
        "token_quantiles": np.quantile(lengths, [0.5, 0.9, 0.99, 1]).tolist()
        if lengths
        else [],
        "effective_cap": cap,
        "content_room": room,
    }
    return sums, stats
