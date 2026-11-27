"""SQLite persistence only. The application indexes are rebuilt from these records."""

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoredDocument:
    id: int
    content: str
    vector: np.ndarray


class DocumentRepository:
    def __init__(self, db_path: Path, model_name: str, dimension: int):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
        # One connection used only by the IndexingService's lock-protected writes.
        self.connection = sqlite3.connect(str(db_path), check_same_thread=False)
        try:
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY CHECK (id > 0),
                    content TEXT NOT NULL,
                    vector BLOB NOT NULL
                )
            """)
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)
            self.connection.commit()

            previous = dict(self.connection.execute("SELECT key, value FROM metadata"))
            if previous:
                if (previous.get("embedding_model") != model_name or
                        previous.get("embedding_dimension") != str(dimension)):
                    raise RuntimeError(
                        "The SQLite index was built with a different embedding model. "
                        "Reindex from the Spring Boot source database or use a new data directory."
                    )
            else:
                # Existing v0.2 DBs have no metadata table. They used the default E5 model.
                legacy_count = self.connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
                if legacy_count and (model_name != "intfloat/multilingual-e5-base" or dimension != 768):
                    raise RuntimeError("Cannot migrate an existing v0.2 index with a changed embedding model")
                if legacy_count:
                    logger.warning("Opening legacy v0.2 index; assuming intfloat/multilingual-e5-base")
                with self.connection:
                    self.connection.executemany(
                        "INSERT INTO metadata(key, value) VALUES (?, ?)",
                        [("embedding_model", model_name), ("embedding_dimension", str(dimension))],
                    )
        except BaseException:
            self.connection.close()
            raise

    def load_all(self) -> list[StoredDocument]:
        documents = []
        for doc_id, content, blob in self.connection.execute(
            "SELECT id, content, vector FROM documents ORDER BY id"
        ):
            vector = np.frombuffer(blob, dtype=np.float32).copy()
            if vector.shape != (self.dimension,):
                raise RuntimeError(
                    f"Invalid vector dimension for document {doc_id}: "
                    f"expected {self.dimension}, got {vector.shape}"
                )
            documents.append(StoredDocument(int(doc_id), content, vector))
        return documents

    def upsert(self, doc_id: int, content: str, vector: np.ndarray) -> None:
        with self.connection:
            self.connection.execute(
                """INSERT INTO documents(id, content, vector) VALUES (?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                     content=excluded.content, vector=excluded.vector""",
                (doc_id, content, sqlite3.Binary(vector.astype(np.float32).tobytes())),
            )

    def delete(self, doc_id: int) -> None:
        with self.connection:
            self.connection.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def close(self) -> None:
        self.connection.close()
