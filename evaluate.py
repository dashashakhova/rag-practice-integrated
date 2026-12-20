import argparse
import asyncio
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import httpx

from quality_audit import assess


async def run_questions(client, questions, strategy, repetitions):
    rows = []
    for question in questions:
        for attempt in range(1, repetitions + 1):
            start = perf_counter()
            request = {
                "question": question["question"], "mode": question.get("mode", "local_only"),
                "top_k": 5, "strategy": strategy,
            }
            try:
                response = await client.post("/ask", json=request)
                output = response.json()
                if not isinstance(output, dict):
                    raise ValueError("Неверная структура ответа")
            except (httpx.HTTPError, ValueError) as exc:
                output = {"status": "error", "error_message": type(exc).__name__}
            rows.append({
                "id": question["id"], "question": question["question"], "mode": request["mode"],
                "attempt": attempt, "status": output.get("status", "error"), "answer": output.get("answer", ""),
                "short_answer": output.get("short_answer", ""),
                "detailed_answer": output.get("detailed_answer", ""),
                "sources": output.get("sources", []), "retrieved": output.get("retrieved", []),
                "external_source": output.get("external_source"), "answer_engine": output.get("answer_engine"),
                "grounding_status": output.get("grounding_status"),
                "latency_ms": round(1000 * (perf_counter() - start), 1),
                "expected_doc_ids": question.get("expected_doc_ids", []),
                "expected_status": question.get("expected_status"),
            })
    return rows


def summarize(rows):
    annotated = [row for row in rows if row["expected_doc_ids"]]
    ranks = []
    for row in annotated:
        expected = set(row["expected_doc_ids"])
        retrieved = [item.get("doc_id") for item in row["retrieved"] if item.get("source_type") == "local"][:5]
        first = next((rank for rank, doc_id in enumerate(retrieved, 1) if doc_id in expected), None)
        ranks.append((first, len(expected.intersection(retrieved)) / len(expected)))

    labeled = [row for row in rows if row["expected_status"]]
    refusals = [row for row in labeled if row["expected_status"] == "insufficient_evidence"]
    predicted = [row for row in labeled if row["status"] == "insufficient_evidence"]
    true = sum(row["status"] == "insufficient_evidence" for row in refusals)
    latency = [row["latency_ms"] for row in rows]

    def proportion(count, total):
        return round(count / total, 4) if total else None

    repeated = {}
    for row in rows:
        repeated.setdefault(row["id"], []).append((row["status"], row["answer"]))
    groups = [values for values in repeated.values() if len(values) > 1]
    return {
        "questions": len(repeated), "responses": len(rows), "search_labeled": len(ranks),
        "hit_rate_at_1": proportion(sum(rank == 1 for rank, _ in ranks), len(ranks)),
        "hit_rate_at_5": proportion(sum(rank is not None for rank, _ in ranks), len(ranks)),
        "recall_at_5": proportion(sum(recall for _, recall in ranks), len(ranks)),
        "mrr_at_5": proportion(sum(1 / rank for rank, _ in ranks if rank), len(ranks)),
        "status_accuracy": proportion(sum(row["status"] == row["expected_status"] for row in labeled), len(labeled)),
        "refusal_precision": proportion(true, len(predicted)),
        "refusal_recall": proportion(true, len(refusals)),
        "refusal_f1": proportion(2 * true, len(predicted) + len(refusals)),
        "errors": sum(row["status"] == "error" for row in rows),
        "external_used": sum(bool((row["external_source"] or {}).get("used")) for row in rows),
        "repeated_groups": len(groups),
        "stable_exact_groups": sum(len(set(values)) == 1 for values in groups),
        "p50_ms": round(median(latency), 1),
        "p95_ms": round(quantiles(latency, n=20, method="inclusive")[18], 1) if len(latency) > 1 else latency[0],
    }


async def main():
    parser = argparse.ArgumentParser(description="Оценка выдачи, ответов и отказов API по JSONL.")
    parser.add_argument("questions", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("evaluation"))
    parser.add_argument("--strategy", choices=("baseline", "final", "both"), default="both")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    questions = [json.loads(line) for line in args.questions.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    questions = questions[:args.limit]
    if not questions or args.repeat < 1:
        parser.error("Нужен непустой набор вопросов и положительное число повторов.")

    args.output.mkdir(parents=True, exist_ok=True)
    strategies = ("baseline", "final") if args.strategy == "both" else (args.strategy,)
    summaries = {}
    async with httpx.AsyncClient(base_url=args.url, timeout=60) as client:
        health = await client.get("/health")
        if health.status_code != 200 or not health.json().get("index_ready"):
            raise SystemExit("Сначала запустите сервис и выполните POST /index.")
        for strategy in strategies:
            rows = await run_questions(client, questions, strategy, args.repeat)
            summaries[strategy] = summarize(rows)
            quality = assess(questions, rows)
            (args.output / f"quality_{strategy}.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
            with (args.output / f"{strategy}.jsonl").open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = json.dumps(summaries, ensure_ascii=False, indent=2)
    (args.output / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    asyncio.run(main())
