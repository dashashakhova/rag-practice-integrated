import asyncio
from urllib.parse import quote
from fastapi import Response
from answer_view import present
from answer_quality import procedural_candidate
from corpus_integrity import sha256
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StringConstraints

from documents import Chunk
from external import WIKIPEDIA_URL, public_query, search_external
from generation import NO_EVIDENCE, extract_answer, generate
from retrieval import Match, SearchIndex, Strategy


load_dotenv(Path(__file__).with_name(".env"))
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("./Dataset_A/documents")
    index_dir: Path = Path("./index")
    external_enabled: bool = False
    external_base_url: str = WIKIPEDIA_URL
    external_timeout: float = 4
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    llm_backend: str = "openai"
    models_dir: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(os.getenv("DATA_DIR", "./Dataset_A/documents")),
            index_dir=Path(os.getenv("INDEX_DIR", "./index")),
            external_enabled=os.getenv("EXTERNAL_ENABLED", "false").lower() in {"true", "1"},
            external_base_url=os.getenv("EXTERNAL_BASE_URL", WIKIPEDIA_URL),
            external_timeout=max(0.1, min(5.0, float(os.getenv("EXTERNAL_TIMEOUT_SEC", "4")))),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_backend=os.getenv("LLM_BACKEND", "openai"),
            models_dir=os.getenv("MODELS_DIR") or None,
        )


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    mode: Literal["local_only", "local_plus_external"] = "local_only"
    top_k: int = Field(default=5, ge=1)
    strategy: Strategy = "final"


class IndexRequest(BaseModel):
    data_dir: str | None = None


def source(chunk: Chunk) -> dict:
    return {
        "doc_id": chunk.doc_id, "source_type": chunk.source_type, "excerpt": chunk.text,
        "url": chunk.url, "location": chunk.location, "title": chunk.title, "chunk_id": chunk.chunk_id,
    }


def shorten(chunk: Chunk, limit: int) -> Chunk:
    if len(chunk.text) <= limit:
        return chunk
    stop = chunk.text.rfind(" ", 0, limit)
    return replace(chunk, text=chunk.text[:stop if stop > 0 else limit])


def model_context(local: list[Match], external: list[Chunk], budget: int = 3700) -> list[Chunk]:
    limit = budget - sum(len(chunk.text) + len(chunk.title) + 50 for chunk in external)
    chosen = []
    for match in local:
        chunk = match.chunk
        length = len(chunk.text) + len(chunk.title) + 50
        if length <= limit:
            limit -= length
            chosen.append(chunk)
    return chosen + external


def create_app(
    settings: Settings | None = None,
    *,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    external_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    if settings.llm_backend not in {"openai", "cpu_selector"}:
        raise ValueError("Unknown LLM_BACKEND")
    use_cpu = settings.llm_backend == "cpu_selector"
    use_model = not use_cpu and bool(settings.llm_base_url and settings.llm_model)
    local_model = urlsplit(settings.llm_base_url).hostname in {"127.0.0.1", "localhost", "::1"}
    generator_name = "cpu_selector" if use_cpu else "llm" if use_model else "extractive"
    if use_cpu:
        from cpu_selector import CPUSelector, MODEL_ID, REVISION

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.index = await asyncio.to_thread(SearchIndex.load, settings.data_dir, settings.index_dir)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            log.warning("Индекс не загружен. Выполните POST /index: %s", type(exc).__name__)
        if use_cpu:
            try:
                app.state.cpu_selector = await asyncio.to_thread(CPUSelector, settings.models_dir)
            except Exception as exc:
                log.error("CPU selector initialization failed: %s", type(exc).__name__)
        yield

    app = FastAPI(title="RAG · кейс 4", lifespan=lifespan)
    app.mount("/web", StaticFiles(directory=Path(__file__).with_name("web")), name="web")
    app.state.index = None
    app.state.cpu_selector = None
    index_lock = asyncio.Lock()

    @app.get("/", include_in_schema=False)
    async def demo():
        return FileResponse(Path(__file__).with_name("demo.html"))

    @app.get("/health")
    async def health():
        snapshot = app.state.index
        return {
            "status": "ok",
            "index_ready": snapshot is not None,
            "documents_indexed": snapshot.document_count if snapshot else 0,
            "chunks_indexed": len(snapshot.chunks) if snapshot else 0,
            "corpus": snapshot.directory.parent.name if snapshot and snapshot.directory.name == "documents" else "",
            "model": MODEL_ID if use_cpu else settings.llm_model if use_model else "",
            "model_revision": REVISION if use_cpu else None,
            "model_ready": app.state.cpu_selector is not None if use_cpu else None,
            "external_enabled": settings.external_enabled,
            "answer_engine": generator_name,
        }

    @app.post("/index")
    async def index(request: IndexRequest | None = None):
        start = perf_counter()
        directory = Path(request.data_dir) if request and request.data_dir else settings.data_dir
        async with index_lock:
            try:
                snapshot = await asyncio.to_thread(SearchIndex.build, directory)
                await asyncio.to_thread(snapshot.save, settings.index_dir)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except OSError as exc:
                log.warning("Индекс не сохранён: %s", type(exc).__name__)
                raise HTTPException(503, "Не удалось сохранить индекс.") from exc
            app.state.index = snapshot
        return {
            "status": "ok",
            "documents_indexed": snapshot.document_count,
            "chunks_indexed": len(snapshot.chunks),
            "elapsed_sec": round(perf_counter() - start, 3),
            "errors": snapshot.errors,
        }

    @app.get("/documents/{digest}")
    async def download(digest: str):
        snapshot = app.state.index
        if snapshot is None or not snapshot.fingerprint:
            raise HTTPException(404, "Нет активного документа")
        for name, checksum in snapshot.fingerprint["documents"].items():
            if checksum != digest or Path(name).stem not in snapshot.by_doc:
                continue
            path = snapshot.directory / name
            if path.is_symlink() or path.resolve().parent != snapshot.directory:
                break
            try:
                raw = await asyncio.to_thread(path.read_bytes)
            except OSError:
                break
            if sha256(raw) != digest:
                break
            return Response(raw, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(name, safe=""),
                                     "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})
        raise HTTPException(404, "Документ изменён или отсутствует в текущем индексе")

    @app.post("/ask")
    async def ask(request: AskRequest):
        result = {
            "answer": "", "short_answer": "", "detailed_answer": "",
            "sources": [],
            "retrieved": [],
            "external_source": {"used": False, "status": "disabled"},
            "answer_engine": generator_name,
        }
        snapshot = app.state.index
        if snapshot is None:
            return JSONResponse(
                status_code=503,
                content={"status": "error", **result, "error_message": "Сначала выполните POST /index."},
            )
        try:
            retrieved, matches = await asyncio.to_thread(snapshot.search, request.question, request.top_k, request.strategy)
            result["retrieved"] = [
                {**source(match.chunk), "rank": rank, "score": round(match.score, 6)}
                for rank, match in enumerate(retrieved, 1)
            ]
            external = []
            query = public_query(request.question) if settings.external_enabled and request.mode == "local_plus_external" else None
            if query and any(procedural_candidate(request.question, {
                    "source_type": m.chunk.source_type, "document_id":m.chunk.doc_id,
                    "chunk_id":m.chunk.chunk_id, "document_title":m.chunk.title,
                    "text":m.chunk.text,
                }) for m in matches):
                query = None
                result["external_note"] = "Найдена инструкция в локальном документе; внешний поиск не требуется."
            if settings.external_enabled and request.mode == "local_plus_external" and not query and "external_note" not in result:
                result["external_note"] = "Внешний поиск не требуется для внутренней процедуры либо не выделена безопасная публичная тема."
            if query:
                external_status, external_chunks = await search_external(
                    query, settings.external_base_url, settings.external_timeout, external_transport
                )
                result["external_source"]["status"] = external_status
                external = list(external_chunks)
            if (local_model and use_model) or use_cpu:
                external = [shorten(chunk, 1300) for chunk in external]
            # Do not dilute public facts with unrelated local matches.
            # Keep the complete ranking for inspection and evaluation.
            weak = max((m.score for m in retrieved), default=0) < 0.13
            if external and weak:
                matches = []
            context = model_context(matches, external, 7600)
            by_id = {chunk.chunk_id: chunk for chunk in context}
            if not context or ((use_model or use_cpu) and not external and (not matches or weak)):
                return {**result, "status": "insufficient_evidence", "answer": NO_EVIDENCE}
            if use_cpu:
                if app.state.cpu_selector is None:
                    raise ValueError("CPU model is unavailable")
                answer = await asyncio.wait_for(asyncio.to_thread(app.state.cpu_selector.answer, request.question, context), timeout=49)
            elif use_model:
                answer = await generate(
                    request.question, context, settings.llm_base_url, settings.llm_model, settings.llm_api_key, llm_transport
                )
            else:
                answer = extract_answer(
                    sorted((Match(by_id[m.chunk.chunk_id], m.score) for m in matches if m.chunk.chunk_id in by_id),
                           key=lambda m: m.score, reverse=True),
                    external,
                )
            result["grounding_status"] = answer.grounding_status
            if answer.status == "insufficient_evidence":
                return {**result, "status": answer.status, "answer": NO_EVIDENCE}
            cited = [by_id[chunk_id] for chunk_id in answer.chunk_ids]
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError, OSError, ImportError) as exc:
            log.warning("Ошибка /ask: %s", type(exc).__name__)
            return JSONResponse(
                status_code=503,
                content={"status": "error", **result, "error_message": "Ошибка поиска или ответа генератора."},
            )

        result["external_source"]["used"] = any(chunk.source_type == "external" for chunk in cited)
        citations = [
            {**source(chunk), "reference": answer.references.get(chunk.chunk_id)}
            for chunk in cited
        ]
        documents = (snapshot.fingerprint or {}).get("documents", {})
        links = {Path(name).stem: "/documents/" + digest for name, digest in documents.items()}
        for item in citations:
            if item["source_type"] == "local":
                item["download_url"] = links.get(item["doc_id"])
        for item in citations:
            exact = answer.evidence_quotes.get(item["chunk_id"])
            if exact and exact in item["excerpt"]:
                item["quote"] = exact
        view_engine = ("cpu_procedure" if answer.grounding_status == "ordered_procedure_from_source"
                       else "llm" if answer.structured else generator_name)
        view = present(request.question, answer.answer, citations, view_engine)
        return {**result, **view, "status": "answered", "answer": answer.answer, "sources": citations}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
