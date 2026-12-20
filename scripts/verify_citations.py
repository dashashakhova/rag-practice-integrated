"""Independently verify local citations in evaluate.py JSONL against original DOCX."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import SearchIndex


def verify_rows(rows, index):
    chunks = {c.chunk_id: c for c in index.chunks}
    checked = 0
    external = 0
    errors = []
    for row in rows:
        sources = row.get("sources") or []
        if row.get("status") == "answered" and not sources:
            errors.append({"id": row.get("id"), "reason": "answered_without_sources"})
        for source in sources:
            if source.get("source_type") == "external":
                external += 1
                continue
            checked += 1
            chunk = chunks.get(source.get("chunk_id"))
            text = source.get("excerpt")
            if not (chunk and isinstance(text, str) and text.strip() and text in chunk.text
                    and (not source.get("quote") or (isinstance(source["quote"], str) and source["quote"] in text))
                    and source.get("doc_id") == chunk.doc_id
                    and source.get("location") == chunk.location):
                errors.append({"id": row.get("id"), "chunk_id": source.get("chunk_id"), "reason": "citation_mismatch"})
    return {"questions": len(rows), "local_citations_checked": checked,
            "local_citations_verified": checked - sum(e["reason"] == "citation_mismatch" for e in errors),
            "external_citations_not_independently_verified": external, "errors": errors}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    idx = SearchIndex.build(args.data_dir)
    if idx.errors:
        raise SystemExit("Indexation errors; cannot verify citations against incomplete corpus")
    rows = [json.loads(line) for line in args.results.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    summary = verify_rows(rows, idx)
    output = json.dumps(summary, ensure_ascii=False, indent=2)
    print(output)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    return int(bool(summary["errors"]))


if __name__ == "__main__":
    sys.exit(main())
