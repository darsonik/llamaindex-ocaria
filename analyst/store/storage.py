"""Supabase Storage helper for PDFs, gzipped parse JSON, and search artifacts."""

import gzip
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from analyst.config import Settings, get_settings
from supabase import Client, create_client


class StorageClient:
    """Wrapper around Supabase Storage using the server-side service role key."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.bucket = self.settings.supabase_storage_bucket
        self._client = client or create_client(
            self.settings.supabase_url,
            self.settings.supabase_service_role_key,
        )

    def upload_bytes(
        self,
        path: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
        upsert: bool = True,
    ) -> str:
        """Upload raw bytes to `path` in the configured bucket and return `path`."""
        self._client.storage.from_(self.bucket).upload(
            path=path,
            file=data,
            file_options={
                "content-type": content_type,
                "upsert": "true" if upsert else "false",
            },
        )
        return path

    def download_bytes(self, path: str) -> bytes:
        """Download raw bytes from `path` in the configured bucket."""
        return self._client.storage.from_(self.bucket).download(path)

    def upload_pdf(self, doc_name: str, pdf_path: str | Path) -> str:
        """Upload a local PDF to `pdfs/{doc_name}.pdf` and return the storage path."""
        remote_path = f"pdfs/{doc_name}.pdf"
        data = Path(pdf_path).read_bytes()
        return self.upload_bytes(remote_path, data, content_type="application/pdf", upsert=True)

    def upload_parse_json_gz(
        self,
        doc_name: str,
        raw_json: dict[str, Any] | list[Any],
    ) -> str:
        """Gzip and upload raw LlamaCloud parse JSON to `parses/{doc_name}.json.gz`."""
        remote_path = f"parses/{doc_name}.json.gz"
        payload = json.dumps(raw_json, ensure_ascii=False).encode("utf-8")
        compressed = gzip.compress(payload)
        return self.upload_bytes(
            remote_path,
            compressed,
            content_type="application/gzip",
            upsert=True,
        )

    def download_parse_json_gz(self, path: str) -> dict[str, Any]:
        """Download and decompress gzipped parse JSON from Storage."""
        compressed = self.download_bytes(path)
        payload = gzip.decompress(compressed).decode("utf-8")
        return json.loads(payload)

    def create_signed_url(self, path: str, *, expires_in: int = 3600) -> str:
        """Generate a short-lived signed URL for a private Storage object."""
        response = self._client.storage.from_(self.bucket).create_signed_url(path, expires_in)
        if isinstance(response, dict):
            signed = response.get("signedURL") or response.get("signedUrl")
            if signed:
                return str(signed)
        raise RuntimeError(f"Unexpected signed URL response from Supabase Storage: {response}")

    def remove_paths(self, paths: Sequence[str]) -> None:
        """Delete one or more object paths from the configured bucket."""
        cleaned = [p for p in paths if p]
        if not cleaned:
            return
        self._client.storage.from_(self.bucket).remove(cleaned)
