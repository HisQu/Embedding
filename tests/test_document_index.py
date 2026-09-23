from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

from embedding.document_index import DocumentIndex, write_index


def sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class DocumentIndexTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "index.json"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write(self, *, model_version: str = "1") -> str:
        return write_index(
            self.path, model_id="offline-model", model_version=model_version,
            preprocessing_version="plain-v1", dimension=2,
            text_hashes={key: sha(key) for key in "qabc"},
            vectors={"q": (1.0, 0.0), "a": (0.8, 0.6),
                     "b": (0.8, -0.6), "c": (0.0, 1.0)},
        )

    def test_load_once_per_revision_and_deterministic_eligible_search(self) -> None:
        first_revision = self.write()
        first = DocumentIndex.load(self.path, first_revision)
        self.assertIs(first, DocumentIndex.load(self.path, first_revision))
        result = first.similar("q", sha("q"), {"c": sha("c"),
                                                "b": sha("b"),
                                                "a": sha("a")}, 2)
        self.assertEqual([hit.document_id for hit in result.hits], ["a", "b"])
        self.assertIsNone(result.reason)
        next_revision = self.write(model_version="2")
        self.assertNotEqual(first_revision, next_revision)
        self.assertIsNot(first, DocumentIndex.load(self.path, next_revision))

    def test_missing_vectors_and_wrong_text_revisions_are_explicit(self) -> None:
        index = DocumentIndex.load(self.path, self.write())
        self.assertEqual(index.similar("missing", "0" * 64, {"a": sha("a")}, 2).reason,
                         "missing_query_vector")
        self.assertEqual(index.similar("q", sha("q"), {"a": "0" * 64}, 2).reason,
                         "no_candidate_vectors")
        self.assertEqual(index.similar("q", sha("q"), {}, 2).reason,
                         "no_eligible_candidates")

    def test_manifest_identity_rejects_tampering_and_invalid_export(self) -> None:
        revision = self.write()
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        payload["vectors"]["a"] = [0.0, 1.0]
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        DocumentIndex._loaded.clear()
        with self.assertRaisesRegex(ValueError, "revision"):
            DocumentIndex.load(self.path, revision)
        with self.assertRaisesRegex(ValueError, "invalid vector norm"):
            write_index(
                self.path, model_id="m", model_version="1",
                preprocessing_version="p", dimension=2,
                text_hashes={"x": "a" * 64}, vectors={"x": (0.0, 0.0)},
            )
        with self.assertRaisesRegex(ValueError, "invalid vector norm"):
            write_index(
                self.path, model_id="m", model_version="1",
                preprocessing_version="p", dimension=2,
                text_hashes={"x": "a" * 64}, vectors={"x": (1.7e308, 1.7e308)},
            )


if __name__ == "__main__":
    unittest.main()
