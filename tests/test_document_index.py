from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

from embedding.document_index import DocumentIndex, _revision, write_index
from embedding.index_provenance import DocumentReference, SegmentReference, whole_document_reference


def sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def reference(key: str):
    return whole_document_reference(
        DocumentReference(key, "project", "corpus", key, "1", sha(key)), key,
        (SegmentReference("body", 0, len(key), sha(key)),),
    )


class DocumentIndexTest(unittest.TestCase):
    def setUp(self) -> None:
        DocumentIndex._loaded.clear()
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
            references={key: reference(key) for key in "qabc"},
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

    def test_cache_is_bounded_and_loaded_content_is_read_only(self) -> None:
        revisions = [self.write(model_version=str(number)) for number in range(4)]
        self.assertEqual(len(DocumentIndex._loaded), 0)
        first = DocumentIndex.load(self.path, revisions[-1])
        with self.assertRaises(TypeError):
            first.text_hashes["q"] = "0" * 64
        with self.assertRaises(TypeError):
            first.vectors["q"] = (0.0, 1.0)
        for number in range(4):
            revision = self.write(model_version=str(number))
            DocumentIndex.load(self.path, revision)
        self.assertEqual(len(DocumentIndex._loaded), 3)
        self.assertNotIn((self.path.resolve(), revisions[0]), DocumentIndex._loaded)

    def test_boolean_schema_version_is_rejected(self) -> None:
        self.write()
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        payload.pop("index_revision")
        payload["schema_version"] = True
        with self.assertRaisesRegex(ValueError, "schema"):
            DocumentIndex(payload, _revision(payload))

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
                text_hashes={"x": sha("x")}, vectors={"x": (0.0, 0.0)},
                references={"x": reference("x")},
            )
        with self.assertRaisesRegex(ValueError, "invalid vector norm"):
            write_index(
                self.path, model_id="m", model_version="1",
                preprocessing_version="p", dimension=2,
                text_hashes={"x": sha("x")}, vectors={"x": (1.7e308, 1.7e308)},
                references={"x": reference("x")},
            )


if __name__ == "__main__":
    unittest.main()
