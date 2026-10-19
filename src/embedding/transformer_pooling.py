'''
Loads Hugging Face encoder models and pools their token vectors into one
L2-normalised vector per text. Used by the FAISS lemma and sentence
flows, which load any AutoModel instead of a SentenceTransformer (PR #23).
'''

from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer


def load_transformer(model_name: str) -> tuple[Any, Any]:
    '''
    Loads the tokenizer and model of a Hugging Face model name or path.
    '''
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model '{model_name}': {e}") from e
    model.eval()
    return tokenizer, model


def embedding_dimension(model: Any) -> int:
    '''
    Returns the size of the model's token vectors.
    '''
    return int(model.config.hidden_size)


def embed_texts(
    tokenizer: Any,
    model: Any,
    texts: list[str],
    mean_pooling: bool = True,
    max_length: int = 512,
) -> np.ndarray:
    '''
    Embeds the texts in one batch. Padding tokens are masked out, so a
    text gets the same vector alone or in a padded batch.

    Args:
        texts (list[str]): Texts to embed
        mean_pooling (bool): If True: mean pooling, else: max pooling
        max_length (int): Longer texts are truncated to this many tokens

    Returns:
        np.ndarray: float32 array of shape (len(texts), dimension)
    '''
    encoded_input = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        token_vectors = model(**encoded_input)["last_hidden_state"]
    mask = encoded_input["attention_mask"].unsqueeze(-1).to(token_vectors.dtype)
    if mean_pooling:
        vectors = (token_vectors * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    else:
        vectors = token_vectors.masked_fill(mask == 0, float("-inf")).max(dim=1).values
    return normalize(vectors.cpu().numpy(), axis=1, norm="l2").astype("float32")
