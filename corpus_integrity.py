"""Optional corpus manifest verification, adapted from EvidenceRAG ingestion."""
import hashlib
import json
import re
from pathlib import Path


def document_paths(directory: Path):
    return sorted(path for path in directory.iterdir()
                  if path.is_file() and path.suffix.lower() == ".docx" and not path.name.startswith("~$"))


def manifest_path(directory: Path):
    local = directory / "manifest.jsonl"
    sibling = directory.parent / "manifest.jsonl"
    if local.is_file():
        return local
    if directory.name.lower() == "documents" and sibling.is_file():
        return sibling
    return None


def read_manifest(directory: Path):
    path = manifest_path(directory)
    if path is None:
        return None
    records = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            doc_id = row["id"]
            digest = row.get("sha256")
            if not isinstance(doc_id, str) or not doc_id or doc_id in records:
                raise ValueError("invalid or duplicate document ID")
            if digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest)):
                raise ValueError("invalid SHA-256")
            records[doc_id] = digest.lower() if digest else None
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Некорректный manifest.jsonl, строка {number}") from exc
    if not records:
        raise ValueError("Пустой manifest.jsonl")
    return records


def sha256(data: bytes):
    return hashlib.sha256(data).hexdigest()


def corpus_fingerprint(directory: Path):
    manifest = manifest_path(directory)
    return {
        "documents": {p.name: sha256(p.read_bytes()) for p in document_paths(directory)},
        "manifest_sha256": sha256(manifest.read_bytes()) if manifest else None,
    }
