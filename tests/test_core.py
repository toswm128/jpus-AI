"""Lightweight tests that do not download AI models."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.repositories.document import DocumentRepository
from app.search.rrf import rrf_merge


class RRFTests(unittest.TestCase):
    def test_shared_document_gets_both_scores(self):
        ranked = rrf_merge([4, 1, 5], [1, 4, 6])
        scores = dict(ranked)
        self.assertAlmostEqual(scores[1], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(scores[4], 1 / 61 + 1 / 62)
        self.assertGreater(scores[4], scores[5])
        self.assertEqual(set(scores), {1, 4, 5, 6})

    def test_empty_results(self):
        self.assertEqual(rrf_merge([], []), [])


class RepositoryTests(unittest.TestCase):
    def test_create_update_delete_and_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "search.sqlite3"
            repo = DocumentRepository(db_path, "test-model", 3)
            vec = np.array([1, 0, 0], dtype=np.float32)
            repo.upsert(101, "Original", vec)
            repo.close()

            repo = DocumentRepository(db_path, "test-model", 3)
            saved = repo.load_all()
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0].id, 101)
            self.assertEqual(saved[0].content, "Original")
            np.testing.assert_array_equal(saved[0].vector, vec)
            repo.upsert(101, "Updated", np.array([0, 1, 0], dtype=np.float32))
            self.assertEqual(repo.load_all()[0].content, "Updated")
            repo.delete(101)
            self.assertEqual(repo.load_all(), [])
            repo.close()

            with self.assertRaisesRegex(RuntimeError, "different embedding model"):
                DocumentRepository(db_path, "other-model", 3)

    def test_legacy_database_is_compatible(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "search.sqlite3"
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY, content TEXT, vector BLOB)")
            vec = np.zeros(768, dtype=np.float32)
            conn.execute("INSERT INTO documents VALUES (1, 'legacy', ?)", (vec.tobytes(),))
            conn.commit()
            conn.close()
            repo = DocumentRepository(db_path, "intfloat/multilingual-e5-base", 768)
            self.assertEqual(repo.load_all()[0].content, "legacy")
            repo.close()


if __name__ == "__main__":
    unittest.main()
