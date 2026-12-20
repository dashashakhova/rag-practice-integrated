"""Hash the repository source/configuration and record package versions.
A manifest is not evidence of model quality or of an official freeze.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "reports" / "release_manifest.json"


def tracked_sources(root=ROOT):
    paths = [p for p in root.iterdir()
             if p.is_file() and (p.suffix in {".py", ".txt", ".md", ".cmd", ".html"} or p.name in {".env.example", ".gitignore", ".gitattributes"})]
    for folder in ("configs", "tests", "scripts", "web"):
        paths.extend(p for p in (root / folder).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts
                     and p.suffix in {".py", ".json", ".jsonl", ".txt", ".md", ".js", ".css", ".html"})
    paths.extend(p for p in (root / "reports" / "demo.jsonl", root / "reports" / "paraphrases.jsonl") if p.is_file())
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths))}


def capture(path=MANIFEST):
    packages = {}
    for package in ("python-docx", "fastapi", "uvicorn", "httpx", "pydantic", "python-dotenv",
                    "scikit-learn", "numpy", "lxml", "torch", "transformers"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    data = {"files": tracked_sources(), "models": json.loads((ROOT / "configs/model_revisions.json").read_text()),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "packages": packages, "note": "Local audit environment; primary model digest and real integrated LLM run not recorded."}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def verify(path=MANIFEST):
    return json.loads(path.read_text(encoding="utf-8"))["files"] == tracked_sources()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    a = p.parse_args()
    if a.verify:
        valid = verify(a.manifest)
        print("SOURCE MANIFEST:", "OK" if valid else "MISMATCH")
        sys.exit(0 if valid else 1)
    print("Source files hashed:", len(capture(a.manifest)["files"]))
