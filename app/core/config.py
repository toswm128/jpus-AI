"""Runtime configuration. Data paths are relative to the project, not the shell CWD."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    embedding_model: str = "intfloat/multilingual-e5-base"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    ollama_model: str = "qwen3.5:4b"
    enable_rewrite: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        configured_dir = Path(os.getenv("JPUS_AI_DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
        if not configured_dir.is_absolute():
            configured_dir = PROJECT_ROOT / configured_dir
        return cls(
            data_dir=configured_dir,
            embedding_model=os.getenv("JPUS_EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
            reranker_model=os.getenv("JPUS_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
            ollama_model=os.getenv("JPUS_OLLAMA_MODEL", "qwen3.5:4b"),
            enable_rewrite=os.getenv("JPUS_REWRITE_ENABLED", "true").lower() not in {"0", "false", "no"},
        )
