# Evaluation tooling only; excluded from the installed embedding package.
"""Lossless token coverage for the local RG experiment; no remote model code."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from sentence_transformers import SentenceTransformer

MODELS = {
    "production": (
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        128,
        64,
    ),
    "bge-m3": ("BAAI/bge-m3", 1024, 16),
    "e5-instruct": ("intfloat/multilingual-e5-large-instruct", 512, 24),
    "granite": ("ibm-granite/granite-embedding-97m-multilingual-r2", 1024, 32),
    "sphilberta": ("bowphs/SPhilBerta", 128, 64),
    "qwen-0.6b": ("Qwen/Qwen3-Embedding-0.6B", 1024, 12),
}
PINS = {
    "granite": "835ad14087e140460703cf0fae09f97d469d65c2",
    "sphilberta": "5d0736d2df4063b862e186e7224e3066cd16ad2c",
    "production": "4328cf26390c98c5e3c738b4460a05b95f4911f5",
    "bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "e5-instruct": "274baa43b0e13e37fafa6428dbc7938e62e5c439",
    "qwen-0.6b": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
}
INSTRUCTION = "Instruct: Retrieve similar medieval Latin register entries for annotation examples.\nQuery: "
EXPERT_INSTRUCTION = "Instruct: Retrieve German ontology classes applicable to this medieval Latin register passage.\nQuery: "


def setup(root):
    os.environ.update(
        HF_HOME=str(root / "hf"),
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    torch.set_num_threads(8)
    torch.manual_seed(20261020)
    torch.cuda.set_per_process_memory_fraction(0.65)


def provision(root, key):
    name = MODELS[key][0]
    info = HfApi(token=False).model_info(name, revision=PINS.get(key))
    license_id = (info.card_data or {}).get("license")
    assert license_id in {"mit", "apache-2.0"}, (name, license_id)
    patterns = ["*.json", "*.txt", "*.model", "*.tiktoken", "README.md", "*LICENSE*"]
    patterns += (
        ["*.safetensors"]
        if any(f.rfilename.endswith(".safetensors") for f in info.siblings)
        else ["pytorch_model.bin"]
    )
    path = snapshot_download(
        name,
        revision=info.sha,
        token=False,
        cache_dir=root / "hf/hub",
        allow_patterns=patterns,
        ignore_patterns=["onnx/*", "openvino/*", "*.onnx"],
    )
    return Path(path), info.sha, license_id


class ChunkEncoder:
    """Normalize each chunk, equal-weight mean per document, normalize again.

    Chunk IDs are passed directly to the tokenizer's special-token builder. There
    is no decode/re-tokenize step, overlap, token truncation or invented regest split.
    Query instruction tokens occupy space in every chunk, never replace source IDs.
    """

    def __init__(self, path, cap, batch, device="cuda"):
        self.model = SentenceTransformer(
            str(path),
            device=device,
            trust_remote_code=False,
            local_files_only=True,
            model_kwargs={"dtype": torch.float32 if device == "cpu" else torch.float16},
        )
        self.cap = min(cap, self.model.max_seq_length)
        self.batch = batch
        self.stats = {}
        self.seconds = 0.0

    @property
    def dimension(self):
        return int(self.model.get_embedding_dimension())

    def encode(self, texts, prompt=""):
        start = time.perf_counter()
        from embedding.token_chunks import encode_token_chunks

        sums, self.stats = encode_token_chunks(
            self.model, texts, cap=self.cap, batch_size=self.batch, prompt=prompt
        )
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
            self.seconds += time.perf_counter() - start
        return sums


def instruction(key, expert=False):
    return (
        (EXPERT_INSTRUCTION if expert else INSTRUCTION)
        if key in {"e5-instruct", "qwen-0.6b"}
        else ""
    )
