import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx

from app import Settings, create_app


def mock_llm(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    data = json.loads(payload["messages"][1]["content"])
    if "дресс-код" in data["question"]:
        answer = {"status": "insufficient_evidence"}
    elif "неизвестную цитату" in data["question"]:
        answer = {"status": "answered", "answer": "Тест", "chunk_ids": ["S999"]}
    elif "UDP" in data["question"]:
        ids = [fragment["id"] for fragment in data["fragments"] if fragment["title"] in {"TCP", "UDP"}]
        answer = (
            {"status": "answered", "answer": "TCP использует соединение, UDP — дейтаграммы.", "chunk_ids": ids}
            if ids else {"status": "insufficient_evidence"}
        )
    else:
        evidence = [
            fragment for fragment in data["fragments"]
            if "Положение об оплате труда" in fragment["title"] and (
                "15го числа текущего месяца" in fragment["text"] or "выплата производится накануне" in fragment["text"]
            )
        ]
        assert len(evidence) == 2, "В контексте отсутствуют пункты 7.3–7.4."
        answer = {
            "status": "answered", "answer": "15-го числа и в последний день месяца, в выходной — накануне.",
            "chunk_ids": [fragment["id"] for fragment in evidence],
        }
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}]})


def mock_wikipedia(request: httpx.Request) -> httpx.Response:
    if request.url.port == 1:
        raise httpx.ConnectError("Проверка недоступности", request=request)
    term = request.url.params["gsrsearch"]
    assert term in {"TCP", "UDP"}
    data = [
        {"pageid": 1, "title": "TCP", "extract": "TCP использует соединение.", "fullurl": "https://ru.wikipedia.org/wiki/TCP"},
        {"pageid": 2, "title": "UDP", "extract": "UDP использует дейтаграммы.", "fullurl": "https://ru.wikipedia.org/wiki/UDP"},
    ]
    return httpx.Response(200, json={"query": {"pages": [p for p in data if p["title"] == term]}})


async def main():
    parser = argparse.ArgumentParser(description="Интеграционная проверка системы на корпусе A.")
    parser.add_argument("dataset", type=Path, help="ZIP-архив Dataset A")
    parser.add_argument("questions", type=Path, help="ZIP-архив контрольных вопросов")
    args = parser.parse_args()

    with ZipFile(args.questions) as archive:
        questions = {
            entry["id"]: entry["question"]
            for entry in map(json.loads, archive.read("eval_questions_A.jsonl").decode("utf-8-sig").splitlines())
        }
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        with ZipFile(args.dataset) as archive:
            archive.extractall(folder)
        settings = Settings(folder / "Dataset_A/documents", folder / "index", external_enabled=True,
                            llm_base_url="https://llm.invalid/v1", llm_model="test-double")
        service = create_app(settings, llm_transport=httpx.MockTransport(mock_llm),
                             external_transport=httpx.MockTransport(mock_wikipedia))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=service), base_url="http://test") as client:
            assert not (await client.get("/health")).json()["index_ready"]
            index = await client.post("/index")
            assert index.status_code == 200, index.text
            assert index.json()["documents_indexed"] == 88 and not index.json()["errors"]
            print(f"A: {index.json()['documents_indexed']} документов, {index.json()['chunks_indexed']} чанков, {index.json()['elapsed_sec']} с")

            qa01 = await client.post("/ask", json={"question": questions["QA-01"]})
            assert qa01.status_code == 200 and qa01.json()["status"] == "answered", qa01.text
            assert {item["location"] for item in qa01.json()["sources"]} == {"п. 7.3", "п. 7.4"}
            qa23 = await client.post("/ask", json={"question": questions["QA-23"]})
            assert qa23.json()["status"] == "insufficient_evidence" and len(qa23.json()["retrieved"]) == 5
            bad = await client.post("/ask", json={"question": "Проверь неизвестную цитату в документе о зарплате"})
            assert bad.status_code == 503 and bad.json()["status"] == "error"
            external = await client.post("/ask", json={"question": questions["QA-28"], "mode": "local_plus_external"})
            assert external.json()["external_source"] == {"status": "ok", "used": True}, external.text
            print("QA-01: обе цитаты; QA-23: отказ и 5 кандидатов; QA-28: внешние ссылки.")

            training = folder / "corpus-switch"
            training.mkdir()
            for path in sorted(settings.data_dir.glob("*.docx"))[:30]:
                copyfile(path, training / f"DEMO-{path.name}")
            switched = await client.post("/index", json={"data_dir": str(training)})
            assert switched.status_code == 200 and switched.json()["documents_indexed"] == 30, switched.text
            assert switched.json()["elapsed_sec"] < 300
            failed = await client.post("/index", json={"data_dir": str(folder / "missing")})
            assert failed.status_code == 422 and (await client.get("/health")).json()["documents_indexed"] == 30

        for enabled, expected_status in ((True, "unavailable"), (False, "disabled")):
            variant = replace(settings, data_dir=training, external_enabled=enabled,
                              external_base_url="http://127.0.0.1:1")
            restarted = create_app(variant, llm_transport=httpx.MockTransport(mock_llm),
                                   external_transport=httpx.MockTransport(mock_wikipedia))
            async with restarted.router.lifespan_context(restarted):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url="http://test") as client:
                    assert (await client.get("/health")).json()["documents_indexed"] == 30
                    external = await client.post("/ask", json={"question": "Расскажите про TCP и UDP", "mode": "local_plus_external"})
                    assert external.status_code == 200 and external.json()["status"] == "insufficient_evidence", external.text
                    assert external.json()["external_source"]["status"] == expected_status, external.text
                    qa01 = await client.post("/ask", json={"question": questions["QA-01"]})
                    assert qa01.status_code == 200 and qa01.json()["status"] == "answered", qa01.text
                    assert all(item["doc_id"].startswith("DEMO-") for item in qa01.json()["retrieved"])
        print(f"Учебная смена корпуса: 30 документов, {switched.json()['elapsed_sec']} с.")
        print("Сбой и отключение внешнего адаптера, восстановление индекса проверены.")


if __name__ == "__main__":
    asyncio.run(main())
