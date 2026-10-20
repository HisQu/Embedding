"""Check all-tail coverage, source order and explicit normalized aggregation."""

from types import SimpleNamespace

import pytest

from embedding.token_chunks import encode_token_chunks

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": [int(t) for t in text.split()]}

    def num_special_tokens_to_add(self, pair):
        return 2

    def prepare_for_model(self, ids, **kwargs):
        return {"input_ids": [0, *ids, 0], "attention_mask": [1] * (len(ids) + 2)}

    def pad(self, chunks, **kwargs):
        size = max(len(c["input_ids"]) for c in chunks)
        return {
            k: torch.tensor([c[k] + [0] * (size - len(c[k])) for c in chunks])
            for k in ["input_ids", "attention_mask"]
        }


class Model:
    tokenizer = Tokenizer()
    device = torch.device("cpu")

    def __init__(self):
        self.seen = []

    def eval(self):
        return self

    def get_embedding_dimension(self):
        return 2

    def __call__(self, features):
        self.seen.extend(features["input_ids"].tolist())
        total = features["input_ids"].sum(dim=1).float()
        return {
            "sentence_embedding": torch.stack([total, torch.ones_like(total)], dim=1)
        }


def test_tail_is_encoded_and_mean_is_renormalized():
    model = Model()
    vectors, stats = encode_token_chunks(model, ["1 2 3 4 5", "9"], cap=4, batch_size=2)
    assert stats["source_tokens"] == 6 and stats["chunks"] == 4
    assert stats["discarded_tokens"] == 0
    assert sorted(t for row in model.seen for t in row if t) == [1, 2, 3, 4, 5, 9]
    chunks = np.array([[3, 1], [7, 1], [5, 1]], dtype=float)
    expected = (chunks / np.linalg.norm(chunks, axis=1, keepdims=True)).sum(axis=0)
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(vectors[0], expected, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)


def test_local_encoder_caps_chunks_at_model_context(tmp_path, monkeypatch):
    from embedding import local_encoder

    model = Model()
    model.max_seq_length = 4
    monkeypatch.setattr(
        local_encoder, "import_module",
        lambda name: SimpleNamespace(SentenceTransformer=lambda *a, **k: model),
    )
    encoder = local_encoder.LocalSentenceTransformer(tmp_path, chunk_tokens=128)
    vectors = encoder.encode(["1 2 3 4 5"])
    assert len(vectors[0]) == 2
    assert all(len(row) <= 4 for row in model.seen)
    assert sorted(t for row in model.seen for t in row if t) == [1, 2, 3, 4, 5]


def test_chunk_size_must_leave_content_room():
    with pytest.raises(ValueError, match="room"):
        encode_token_chunks(Model(), ["1"], cap=2, batch_size=1)


def test_query_manifest_rejects_a_different_chunk_size():
    from embedding.cli.commands import _encoder

    with pytest.raises(ValueError, match="differs"):
        _encoder(
            SimpleNamespace(),
            1,
            SimpleNamespace(chunk_tokens=8),
            "raw+token-chunk-mean-v1:4",
        )


def test_byte_level_prefix_uses_concatenated_tokenization():
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(tokenizers.models.BPE())
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.train_from_iterator(
        ["Query: Fictivus clericus."] * 10,
        tokenizers.trainers.BpeTrainer(vocab_size=100, special_tokens=["[PAD]"]),
    )

    class ByteTokenizer(Tokenizer):
        backend_tokenizer = backend
        model_input_names = ("input_ids", "attention_mask")

        def __call__(self, text, **kwargs):
            return {"input_ids": backend.encode(text, add_special_tokens=False).ids}

        def num_special_tokens_to_add(self, pair):
            return 0

    model = Model()
    model.tokenizer = ByteTokenizer()
    expected = backend.encode("Query: Fictivus clericus.", add_special_tokens=False).ids
    encode_token_chunks(
        model, ["Fictivus clericus."], cap=64, batch_size=1, prompt="Query: "
    )
    assert model.seen == [expected]


def test_cli_freezes_query_instruction_without_prefixing_documents(
    tmp_path, monkeypatch
):
    import json

    from embedding.cli import commands, main

    prompts = []
    caps = []

    class Encoder:
        dimension = 3

        def __init__(self, path, **kwargs):
            prompts.append(kwargs.get("prompt", ""))
            caps.append(kwargs.get("chunk_tokens"))

        def encode(self, texts):
            return [[1.0, float(len(text)), 2.0] for text in texts]

    monkeypatch.setattr(commands, "LocalSentenceTransformer", Encoder)
    revision = "a" * 40
    repo = tmp_path / "cache/models--fictional--encoder"
    (repo / "snapshots" / revision).mkdir(parents=True)
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        json.dumps(
            {
                "document_key": "doc",
                "document_id": "doc",
                "project_id": "p",
                "corpus_id": "c",
                "revision": "r",
                "text": "Fictivus clericus",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    index = tmp_path / "index.json"
    cache = [
        "--model-cache",
        str(tmp_path / "cache"),
        "--model-id",
        "fictional/encoder",
        "--model-revision",
        revision,
    ]
    prefix = "Instruct: Retrieve passages.\nQuery: "
    assert (
        main(
            [
                "index",
                "build",
                "--index",
                str(index),
                "--documents",
                str(documents),
                "--chunk-tokens",
                "128",
                "--query-instruction",
                prefix,
                *cache,
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "index",
                "query",
                "--index",
                str(index),
                "--model-cache",
                str(tmp_path / "cache"),
                "--text",
                "clericus",
            ]
        )
        == 0
    )
    assert prompts == ["", prefix]
    assert caps == [128, 128]
