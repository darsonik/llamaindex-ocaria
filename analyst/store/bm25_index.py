"""BM25 keyword index builder, masked retriever, and Supabase Storage persistence."""

import io
import json
import shutil
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import bm25s
import numpy as np

from analyst.store.storage import StorageClient

_CHUNK_META_FILENAME = "chunk_meta.json"
DEFAULT_BM25_REMOTE_PATH = "indexes/bm25s_index.zip"


class BM25Index:
    """In-memory and serializable `bm25s` index paired with chunk metadata."""

    def __init__(
        self,
        retriever: bm25s.BM25,
        chunk_meta: list[dict[str, Any]],
    ) -> None:
        self.retriever = retriever
        self.chunk_meta = chunk_meta

    @classmethod
    def build(cls, chunks: Sequence[dict[str, Any]]) -> BM25Index:
        """Build a `BM25Index` from ordered chunk records."""
        if not chunks:
            raise ValueError("Cannot build BM25Index from an empty chunk list.")

        texts: list[str] = []
        meta: list[dict[str, Any]] = []
        for chunk in chunks:
            header = str(chunk.get("contextual_header") or "").strip()
            content = str(chunk.get("content") or "").strip()
            combined = f"{header}\n{content}".strip() if header else content
            texts.append(combined)
            meta.append(
                {
                    "chunk_id": str(chunk["chunk_id"]),
                    "document_id": str(chunk["document_id"]),
                    "page_number": int(chunk["page_number"]),
                }
            )

        corpus_tokens = bm25s.tokenize(texts, stopwords="english", show_progress=False)
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens, show_progress=False)
        return cls(retriever=retriever, chunk_meta=meta)

    def search(
        self,
        query: str,
        *,
        top_k: int = 50,
        allowed_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks matching `query`, optionally masked to `allowed_document_ids`."""
        if not self.chunk_meta or top_k < 1 or not query.strip():
            return []

        weight_mask: np.ndarray | None = None
        eligible_count = len(self.chunk_meta)
        if allowed_document_ids is not None:
            if not allowed_document_ids:
                return []
            mask_values = [
                1.0 if m["document_id"] in allowed_document_ids else 0.0
                for m in self.chunk_meta
            ]
            eligible_count = int(sum(mask_values))
            if eligible_count == 0:
                return []
            weight_mask = np.asarray(mask_values, dtype=np.float32)

        effective_k = min(top_k, eligible_count)
        query_tokens = bm25s.tokenize([query], stopwords="english", show_progress=False)
        if not query_tokens.ids or not query_tokens.ids[0]:
            return []

        indices, scores = self.retriever.retrieve(
            query_tokens,
            k=effective_k,
            weight_mask=weight_mask,
            show_progress=False,
        )

        hits: list[dict[str, Any]] = []
        for idx, score in zip(indices[0].tolist(), scores[0].tolist(), strict=True):
            score_f = float(score)
            if score_f <= 0.0:
                continue
            meta = self.chunk_meta[int(idx)]
            if allowed_document_ids is not None and meta["document_id"] not in allowed_document_ids:
                continue
            hits.append(
                {
                    "chunk_id": meta["chunk_id"],
                    "document_id": meta["document_id"],
                    "page_number": meta["page_number"],
                    "score": score_f,
                    "rank": len(hits) + 1,
                }
            )
        return hits

    def save_local(self, directory: Path) -> Path:
        """Persist `bm25s` index files and chunk metadata into `directory`."""
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(directory), show_progress=False)
        (directory / _CHUNK_META_FILENAME).write_text(
            json.dumps(self.chunk_meta, ensure_ascii=False),
            encoding="utf-8",
        )
        return directory

    @classmethod
    def load_local(cls, directory: Path) -> BM25Index:
        """Load a persisted `BM25Index` from `directory`."""
        meta_path = directory / _CHUNK_META_FILENAME
        if not meta_path.is_file():
            raise FileNotFoundError(f"BM25 chunk metadata not found: {meta_path}")
        chunk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        retriever = bm25s.BM25.load(str(directory), load_corpus=False, show_progress=False)
        return cls(retriever=retriever, chunk_meta=chunk_meta)

    def upload_to_storage(
        self,
        storage: StorageClient,
        local_dir: Path,
        *,
        remote_path: str = DEFAULT_BM25_REMOTE_PATH,
    ) -> str:
        """Save locally, zip the index directory, and upload to Supabase Storage."""
        self.save_local(local_dir)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(local_dir.rglob("*")):
                if file_path.is_file():
                    zf.write(file_path, arcname=file_path.relative_to(local_dir).as_posix())
        return storage.upload_bytes(
            remote_path,
            buf.getvalue(),
            content_type="application/zip",
            upsert=True,
        )

    @classmethod
    def download_from_storage(
        cls,
        storage: StorageClient,
        local_dir: Path,
        *,
        remote_path: str = DEFAULT_BM25_REMOTE_PATH,
    ) -> BM25Index:
        """Download zipped BM25 index from Supabase Storage, extract, and load."""
        archive_bytes = storage.download_bytes(remote_path)
        if local_dir.exists():
            shutil.rmtree(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r") as zf:
            zf.extractall(local_dir)
        return cls.load_local(local_dir)
