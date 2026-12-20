"""Local regression checks for the optional C exercise. Run with Ollama online."""
import asyncio
from dataclasses import replace
from pathlib import Path

import httpx

from app import Settings, create_app


async def check():
    base = replace(Settings.from_env(), data_dir=Path("Dataset_C/documents"), index_dir=Path("index/C"))
    assert base.llm_base_url.startswith("http://127.0.0.1:") and base.llm_model
    for enabled, url in [(False, base.external_base_url), (True, "http://127.0.0.1:1"), (True, base.external_base_url)]:
        service = create_app(replace(base, external_enabled=enabled, external_base_url=url))
        async with service.router.lifespan_context(service), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service), base_url="http://test"
        ) as client:
            assert (await client.get("/health")).json()["documents_indexed"] == 8

            async def ask(question, mode="local_plus_external"):
                result = await client.post("/ask", json={"question": question, "mode": mode})
                data = result.json()
                print(result.status_code, data["external_source"], data["answer"][:380], flush=True)
                assert result.status_code == 200 and len(data["retrieved"]) == 5
                return data

            result = await ask("Как расшифровывается TCP и чем он отличается от UDP?")
            if not enabled or url.endswith(":1"):
                assert result["external_source"]["status"] in ({"disabled"} if not enabled else {"unavailable","timeout","error"})
                local = await ask("Как подтвердить бронь переговорной «Контур»?")
                assert local["status"] == "answered" and {s["doc_id"] for s in local["sources"]} == {"C-ROOM-001"}
            else:
                assert result["external_source"] == {"used": True, "status": "ok"}
                assert {s["doc_id"] for s in result["sources"]} == {"TCP", "UDP"}
                rag = await ask("Что такое RAG?")
                assert rag["external_source"]["used"] and "RAG" in rag["sources"][0]["excerpt"]
                assert all(s["url"].startswith("https://ru.wikipedia.org/") for s in rag["sources"])
                for question, ids, terms in [
                    ("До какого времени подают заявку на разовый пропуск для посетителя?", {"C-GUEST-001"}, ["14:00"]),
                    ("Сколько человек помещается в зале «Маяк» и в переговорной «Контур»?", {"C-ROOM-001", "C-HALL-001"}, ["12","36"]),
                    ("Сколько стоит аренда зала «Маяк»?", set(), []),
                ]:
                    r = await ask(question, "local_only")
                    assert {s["doc_id"] for s in r["sources"]} == ids
                    assert all(term in r["answer"] for term in terms)
                    assert r["status"] == ("answered" if ids else "insufficient_evidence")


if __name__ == "__main__":
    asyncio.run(check())
