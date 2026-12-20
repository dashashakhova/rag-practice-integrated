"""One external provider: the configured MediaWiki Action API."""
import asyncio
import json
import os
import re
from collections.abc import Sequence
from typing import Literal
from urllib.parse import urlsplit

import httpx

from documents import Chunk

ExternalStatus = Literal["ok", "disabled", "unavailable", "timeout", "error"]
WIKIPEDIA_URL = "https://ru.wikipedia.org/w/api.php"
def user_agent() -> str:
    contact = os.getenv("WIKIMEDIA_CONTACT", "").strip()
    if not re.fullmatch(r"(?:https://|[\w.+-]+@)[\x21-\x7e]{3,180}", contact):
        contact = "educational knowledge retrieval"
    return f"RAGPractice/2.0 ({contact}) httpx/{httpx.__version__}"

# The adapter has no access to the index. Reject sensitive patterns locally,
# before forming any network request. This is a heuristic, not a DLP service.
PRIVATE = re.compile(
    r"@|://|www\.|[\\/_]|(?:\d[ ().-]*){7,}|\b(?:\d{1,3}\.){3}\d{1,3}\b|"
    r"\b[a-zа-я0-9]+(?:-[a-zа-я0-9]+)+-\d+\b|\b\w{28,}\b|"
    r"\b(?:секрет|парол|токен|логин|конфиденц|внутренн|сотрудник|пропуск|"
    r"брон[ьи]|бронир|переговорн|посетител|инн\b|снилс|паспорт|телефон|"
    r"password|bearer|api.key|secret|token|наш[аиуео]?\b)", re.I
)
STOP = set("""а в и на по из с со от о об про для до у за к ли не без или под при
как чем что это такое такой такая такие кто где какой какая какие когда почему зачем
сколько какого каком каких чем расскажи объясни пожалуйста мне значит означает
работает работают покажи найди дай определение кратко чем отличается отличаются
между разница применяется используется можно узнать подробнее про есть ты знаешь""".split())
WORD = re.compile(r"[a-zа-яё0-9]+(?:[-+][a-zа-яё0-9]+)*", re.I)


def public_query(question: str) -> tuple[str, ...]:
    """Return up to two short search terms, derived solely from user input."""
    text = re.sub("[–‑—]", "-", question.strip())
    if not text or PRIVATE.search(text):
        return ()
    # Internal procedures are not public encyclopedia questions. Do not send
    # their wording or use an ambiguous isolated product name as a substitute.
    if re.search(r"\bкорпоративн\w*\b|\bлокальн\w+ регламент\w*\b", text, re.I) and re.search(
            r"\b(?:как (?:созда|оформ|настро|подключ|установ|измен|добав|отправ|получ)|порядок|инструкци)\w*", text, re.I):
        return ()
    # Standard identifiers, independent of the particular law or standard.
    code = re.search(r"\b(?:\d{1,5}\s*-\s*ФЗ|(?:RFC|ГОСТ|ISO)\s*\d{1,6})\b", text, re.I)
    if code:
        return (code[0],)
    # Prefer the actual question over introductory statements.
    subject = re.split(r"(?<=[.!?])\s+", text)[-1]
    subject = re.sub(r"(?i)^(?:что такое|расскажи(?:те)? (?:мне )?(?:про|о)|как работает)\s+", "", subject)
    words = [w for w in WORD.findall(subject) if w.lower() not in STOP and len(w) > 1]
    latin = list(dict.fromkeys(w for w in words if w.isascii() and w.isalpha()))
    comparing = re.search(r"сравн|отлич|разниц|\bvs\b", subject, re.I)
    if latin and (comparing or (len(latin) == 2 and " и " in subject.lower())):
        return tuple(w for w in latin if w.lower() != "vs")[:2]
    if len(latin) == 1 and re.search("[А-Яа-яЁё]", subject):
        # Keep a supplied public category of the named entity to disambiguate
        # homonyms. No values are inferred from local documents.
        if re.search(r"\bпочтов\w*\s+клиент\w*\b", subject, re.I):
            return (latin[0] + " почтовый клиент",)
        return (latin[0],)
    if re.search(r"\b(?:ИП|ООО|АО|ЗАО)\b|[А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+", subject):
        return ()
    if len(words) > 7:
        return ()
    if comparing:
        parts = re.split(r"\s+(?:и|от)\s+", subject, maxsplit=1, flags=re.I)
        if len(parts) == 2:
            topics = tuple(" ".join(w for w in WORD.findall(part)
                                    if w.lower() not in STOP and len(w) > 1) for part in parts)
            if all(1 < len(t) <= 50 and not t.isdigit() for t in topics):
                return topics
    term = " ".join(words)
    return (term,) if term and len(term) <= 80 and not term.isdigit() else ()


def infobox_dates(raw: str) -> str:
    """Retain sourced dates often omitted from a plain-text article lead."""
    fields = []
    for key, value in re.findall(r"(?m)^\|\s*([^=\n]{1,40})=([^\n]{1,250})", raw):
        key = key.strip()
        if not re.match(r"^(?:дат[аы] |принят|одобрен|подписан|вступил|опубликован|основан)", key, re.I):
            continue
        value = re.sub(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]", r"\1", value)
        value = re.sub(r"\{\{дата\|(\d+)\|(\d+)\|(\d+)[^}]*}}", r"\1.\2.\3", value)
        if re.search(r"\b\d{4}\b", value) and not re.search(r"[<>{}]", value):
            fields.append(f"{key}: {value.strip()}")
    return "\n".join(fields[:6])


async def lookup(client: httpx.AsyncClient, base_url: str, term: str) -> list[Chunk]:
    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "search", "gsrsearch": term, "gsrnamespace": 0, "gsrlimit": 1,
        "prop": "extracts|info|revisions", "inprop": "url", "explaintext": 1,
        "exchars": 1600, "rvprop": "content", "rvsection": 0, "rvslots": "main",
    }
    async with client.stream("GET", base_url, params=params) as response:
        response.raise_for_status()
        body = bytearray()
        async for part in response.aiter_bytes():
            body.extend(part)
            if len(body) > 1_000_000:
                raise ValueError("MediaWiki response too large")
    payload = json.loads(body)
    if "error" in payload:
        raise ValueError("MediaWiki API error")
    chunks = []
    for page in payload.get("query", {}).get("pages", [])[:1]:
        url = page["fullurl"]
        if urlsplit(url).scheme not in {"http", "https"} or urlsplit(url).hostname != urlsplit(base_url).hostname:
            raise ValueError("Unexpected article URL")
        rev = (page.get("revisions") or [{}])[0]
        dates = infobox_dates(rev.get("slots", {}).get("main", {}).get("content", ""))
        extract = page.get("extract", "").strip()
        if extract:
            location = "Карточка и начало статьи" if dates else "Начало статьи"
            chunks.append(Chunk(f"wiki-{page['pageid']}", page["title"], location,
                                (dates + "\n" + extract).strip(), page["title"], "external", url))
    return chunks


async def search_external(
    query: tuple[str, ...], base_url: str, timeout: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[ExternalStatus, Sequence[Chunk]]:
    if not query:
        return "disabled", ()
    try:
        async with asyncio.timeout(min(timeout, 5.0)):
            async with httpx.AsyncClient(timeout=timeout, transport=transport,
                                         headers={"User-Agent": user_agent() if urlsplit(base_url).hostname == "ru.wikipedia.org" else "RAGPractice/2.0"}) as client:
                results = await asyncio.gather(*(lookup(client, base_url, term) for term in query[:2]),
                                               return_exceptions=True)
                articles = {}
                for group in results:
                    if isinstance(group, BaseException):
                        raise group
                    articles.update((item.chunk_id, item) for item in group)
                return "ok", list(articles.values())
    except (TimeoutError, httpx.TimeoutException):
        return "timeout", ()
    except (httpx.NetworkError, httpx.ProxyError):
        return "unavailable", ()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return "error", ()
