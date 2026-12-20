"""Conservative evidence preparation and validation for CPU synthesis.

All evidence is extracted from the current corpus. No dataset-specific answers,
question IDs or reference answers enter this module.
"""
import json
import re
from collections import defaultdict

from cpu_evidence import covered, match, normalize, words, eligible_candidate
from grounding import unsupported_literals
from generation import full_dates

ACTION = re.compile(r"\b(?:необходимо|нужно|следует|перей(?:ти|дите|дем)|откр(?:ыть|ойте|ываем)|выб(?:рать|ерите|ираем)|вве(?:сти|дите|дем)|наж(?:ать|мите|имаем)|заполн(?:ить|ите|яем)|укаж(?:ите|ем)|указ(?:ать|ываем)|пропиш(?:ите|ем)|скопир(?:овать|уйте|уем)|скача(?:ть|йте|ем)|сохран(?:ить|ите|яем)|выполн(?:ить|ите|яем)|направ(?:ить|ьте|ляем)|добав(?:ить|ьте|ляем)|созда(?:ть|йте|ем))\b", re.I)
PROCEDURE = re.compile(r"(?:^|[.!?]\s+)\s*как\s+(?:созда|оформ|настро|подключ|установ|измен|добав|удали|отправ|получ|заполн|зарегистр|перене|перемест|сохран|выполн|сдела|откр|подать)", re.I)
COMPOUND = re.compile(r"\b(?:и\s+(?:какой|куда|когда|сколько|в какую|что|как)|сравн\w*|отлич\w*)\b", re.I)
TOC = re.compile(r"\.{5,}|ошибка!\s*закладка|^\s*оглавление\s*$", re.I | re.M)
BOILERPLATE = re.compile(r"учебный документ.{0,150}(?:псевдоним|учебных целей)", re.I | re.S)
ID_TOKEN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\b[A-Z][A-Z0-9-]{1,}\b|\b\d+(?:[.,]\d+)?\b")
# Common answer connective words. They are allowed for presentation, not used
# as evidence. All numbers, dates and explicit technical identifiers are checked separately.
CONNECT = set("сначала затем после далее таким образом необходимо нужно следует можно откройте перейдите выберите введите укажите нажмите заполните пропишите сохраните выполните инструкция шаг шаги выполнить открыть перейти выбрать вводить введение ввести нажать заполнить указать содержит предусматривает используется требуется составляет установлен установлено ответ сведения источник данные согласно".split())

def procedure(question):
    return bool(PROCEDURE.search(question))

def echo_only(question, passage, title=""):
    """Detect text that only restates the topic, with no new content."""
    p = words(passage)
    if not p:
        return True
    if BOILERPLATE.search(passage) or TOC.search(passage):
        return True
    topics = words(question + " " + title)
    novel = {w for w in p if not any(match(w, t) for t in topics) and w not in CONNECT}
    # Repeating the title or the question in declarative form isn't evidence.
    return not novel and not any(w.isdigit() for w in p)

def procedural_candidate(question, hit):
    """Allow an actual ordered procedure under a strongly matching title.

    Bounded and high precision: don't use a generic procedure from an unrelated
    document, and don't treat one procedure as answering a compound question.
    """
    if not procedure(question) or COMPOUND.search(question):
        return None
    if hit.get("source_type") != "local":
        return None
    text = hit["text"]
    title = hit.get("document_title", "")
    terms = set(words(question))
    title_terms = set(words(title))
    if len(title_terms) < 3 or len(covered(title_terms, question)) / len(title_terms) < .8:
        return None
    if not 30 <= len(text) <= 1200 or echo_only(question, text, title):
        return None
    actions = [line for line in text.splitlines() if ACTION.search(line)]
    if len(actions) < 2 or not covered(terms, text):
        return None
    return dict(document_id=hit["document_id"], chunk_id=hit["chunk_id"], quote=text,
                title=title, coverage=len(covered(terms,text+" "+title))/max(1,len(terms)),
                matched=len(covered(terms,text)), score=3.0, terms=len(terms),
                source_type="local", procedural=True)

def extended_regions(text):
    """Contiguous exact regions outside table-of-contents lines.

    Preserve whole lists and procedures; avoid clipping to a single sentence.
    The original chunk and offsets remain the citation authority.
    """
    lines = []
    for line in text.splitlines(keepends=True):
        if TOC.search(line) or BOILERPLATE.search(line):
            if lines:
                yield "".join(lines).strip()
                lines = []
        else:
            lines.append(line)
    if lines:
        yield "".join(lines).strip()

def complex_question(question):
    return bool(COMPOUND.search(question) or re.search(
        r"\b(?:последовательност\w*|перечисл\w*|лимит\w*|сравн\w*|услови\w*)\b", question, re.I))

def expanded_candidates(question, hits):
    """Supply wider evidence for compound/list questions only.

    Admission is evidence preparation, not a decision to answer. At least
    two content terms must be present in the region. The model still has to
    choose relevant evidence and can refuse.
    """
    if not complex_question(question):
        return []
    terms = set(words(question)) - {"нужно", "его", "необходимо", "указываются", "установлены"}
    if len(terms) < 4:
        return []
    ranked = []
    for rank,h in enumerate(hits):
        if h["source_type"] != "local":
            continue
        title_hits=covered(terms,h.get("document_title",""))
        for quote in extended_regions(h["text"]):
            if not 100<=len(quote)<=1500 or echo_only(question,quote,h.get("document_title","")):
                continue
            hits_here=covered(terms,quote)
            combined=hits_here|title_hits
            if len(hits_here)<2 or len(combined)/len(terms)<.27:
                continue
            score=len(hits_here)/len(terms)+.2*len(title_hits-hits_here)/len(terms)+.1/(1+rank)
            ranked.append(dict(document_id=h["document_id"],chunk_id=h["chunk_id"],
                quote=quote,title=h.get("document_title",""),coverage=len(combined)/len(terms),
                matched=len(hits_here),score=score,terms=len(terms),source_type="local",expanded=True))
    ranked.sort(key=lambda c:(-c["score"],c["chunk_id"]))
    return ranked[:5]

def candidates_for(question, hits, ranker, limit=8):
    """Select a bounded, diverse set of exact excerpts; never use gold labels."""
    special = [c for h in hits if (c := procedural_candidate(question,h))]
    ranked = ranker(question, hits, limit=32, reject=echo_only)
    expanded = expanded_candidates(question,hits)
    result = []
    used = set()
    for c in special + expanded + ranked:
        if c.get("source_type") != "local":
            continue
        if not (c.get("procedural") or c.get("expanded") or eligible_candidate(c)):
            continue
        if echo_only(question,c["quote"],c["title"]):
            continue
        key = (c["chunk_id"],c["quote"])
        if key in used:
            continue
        used.add(key)
        result.append(c)
    # First pass across different chunks, then add useful alternatives from the same chunk.
    # This permits evidence from more than one document without flooding the prompt.
    first, rest, seen = [], [], set()
    for c in result:
        if c["chunk_id"] in seen:
            rest.append(c)
        else:
            first.append(c)
            seen.add(c["chunk_id"])
    return (first + rest)[:limit]

def parse_synthesis(raw):
    """Require a single valid JSON object; don't guess corrupted citations."""
    raw = raw.strip()
    raw = re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", raw, flags=re.I)
    payload = json.loads(raw)
    if not isinstance(payload,dict) or payload.get("status") not in {"answered","insufficient_evidence"}:
        raise ValueError("Invalid synthesis format")
    if payload["status"] == "insufficient_evidence":
        return None
    answer, ids = payload.get("answer"), payload.get("evidence_ids")
    if not isinstance(answer,str) or not answer.strip() or len(answer)>2000:
        raise ValueError("Invalid synthesis answer")
    if not isinstance(ids,list) or not ids or not all(type(i) is int for i in ids):
        raise ValueError("Missing or invalid evidence references")
    return answer.strip(),list(dict.fromkeys(ids))

def grounding_rejection(question, answer, candidates):
    """Return a reason code, not document text."""
    texts = [c["quote"] for c in candidates]
    evidence = "\n".join(texts)
    if echo_only(question, answer):
        return "question_echo_or_metadata"
    if unsupported_literals(answer,texts) or full_dates(answer)-set().union(*(full_dates(t) for t in texts)):
        return "unsupported_number_or_date"
    # Extra checks catch plain numbers and technical identifiers not covered by units.
    # Ignore numbered list labels; they are formatting, not facts.
    clean = re.sub(r"(?m)^\s*\d+[.)]\s*", "", answer)
    fact_tokens = {x.casefold() for x in ID_TOKEN.findall(clean)}
    available = {x.casefold() for x in ID_TOKEN.findall(evidence)}
    if fact_tokens-available:
        return "unsupported_identifier"
    # A generated statement must share substantive terms with the actual cited
    # excerpts, not simply with the question or an unrelated title.
    ev_terms = words(evidence)
    for statement in re.split(r"(?<=[.!?])\s+|\n+",clean):
        terms = {w for w in words(statement) if w not in CONNECT}
        if not terms:
            continue
        matched = {w for w in terms if any(match(w,e) for e in ev_terms)}
        if not matched or len(matched)/len(terms)<.60:
            return "sentence_without_lexical_support"
    # If a high-confidence, short ordered procedure is the evidence, require
    # support from each actionable line rather than a partial answer.
    generated = words(answer)
    for c in candidates:
        if not c.get("procedural"):
            continue
        for line in c["quote"].splitlines():
            if not ACTION.search(line):
                continue
            terms = {w for w in words(line) if w not in CONNECT and not w.isdigit()}
            if terms and not any(any(match(t,g) for g in generated) for t in terms):
                return "incomplete_procedure"
    return None

def grounded_synthesis(question, answer, candidates):
    """Check observable grounding constraints; not a semantic entailment oracle."""
    return grounding_rejection(question,answer,candidates) is None

def readable_procedure(text):
    """Turn source lines into grammatical, ordered sentences, without new facts.

    Source stays unchanged in citations. We only normalize list markers and
    punctuation; rewrite a few common Russian instruction infinitives.
    """
    mapping = {"открыть":"Откройте", "перейти":"Перейдите", "выбрать":"Выберите",
               "ввести":"Введите", "нажать":"Нажмите", "заполнить":"Заполните",
               "указать":"Укажите", "сохранить":"Сохраните", "скопировать":"Скопируйте",
               "скачать":"Скачайте", "направить":"Направьте", "выполнить":"Выполните",
               "добавить":"Добавьте", "создать":"Создайте"}
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[.)]\s*|[➢•●–-]\s*)", "",line.strip())
        if not line:
            continue
        prefix = re.match(r"^(?:(?:необходимо|нужно|следует)\s+)?([а-яё]+)\b", line,re.I)
        if prefix and prefix[1].casefold() in mapping:
            line=mapping[prefix[1].casefold()]+line[prefix.end():]
        # Normalize unquoted UI labels only in explicit imperative instructions.
        label = re.fullmatch(r'(Перейдите в пункт) ([^«».,:;!?]+)[.!]?', line, re.I)
        if label:
            line = f'{label[1]} «{label[2][0].upper() + label[2][1:]}»'
        field = re.fullmatch(r'В окно ([^«».,:;!?]+?) пропишите (.+?)[.!]?', line, re.I)
        if field:
            line = f'В окне «{field[1][0].upper() + field[1][1:]}» укажите {field[2]}'
        # Preserve internal numbers, spelling and source meaning.
        line = line.rstrip(";:").strip()
        if line[-1:] not in ".!?":
            line += "."
        lines.append(line)
    return "\n".join(lines)

def quoted_sources(candidates):
    """Keep verbatim spans; if multiple spans in one chunk are cited, expose
    the full source chunk instead of concatenating disconnected excerpts."""
    grouped = defaultdict(list)
    for c in candidates:
        grouped[c["chunk_id"]].append(c["quote"])
    return {key: excerpts[0] for key, excerpts in grouped.items() if len(set(excerpts))==1}
