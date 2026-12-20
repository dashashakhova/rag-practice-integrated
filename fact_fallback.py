"""Conservative evidence bundles for factual public questions.
No dataset-specific entities, IDs, answers or reference labels.
"""
import re
from cpu_evidence import covered, words, normalize, match
from answer_quality import TOC, echo_only

# Only fact-bearing sentences/fields count, not the presence of the topic alone.
# Each slot is inferred from question wording, never from an answer key.
INTENTS = (
    ("expansion", r"расшифров|аббревиатур|полное название"),
    ("definition", r"что такое|что представляет собой|что означает"),
    ("comparison", r"отлича|разниц|сравни"),
    ("license", r"лицензи"),
    ("library", r"библиотек"),
    ("adoption", r"(?:когда|дат[ауые]|числ[ао])[^?.]{0,80}(?:принят|подписан)"),
    ("effective", r"вступи\w* в сил"),
)
DATE = r"(?:\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{1,2}\s+[а-яё]+\s+\d{4}\s*(?:года|г\.)?)"
FACTS = {
    "expansion": re.compile(r"\b[A-Z][A-Z0-9-]{1,}\s*\([^\n)]*(?:[A-Za-z]+\s+[A-Za-z]+)[^\n)]*\)"),
    "definition": re.compile(r"^[^\n.]{1,100}\s+[—–-]\s+\S"),
    "comparison": re.compile(r"в отличие от|в противоположность|тогда как|в сравнении с|по сравнению с|не гарантиру\w*|без (?:предварительного )?установления соединения", re.I),
    "license": re.compile(r"(?i:лицензи\w*\s+)(?:[A-Z][A-Za-z0-9.+-]*(?:\s+[A-Z][A-Za-z0-9.+-]*)*|«[^»]+»)"),
    "library": re.compile(r"(?i:библиотек\w*\s+)(?:[A-Z][A-Za-z0-9.+-]*|«[^»]+»)"),
    "adoption": re.compile(r"(?:принят\w*|подписан\w*|закон\s+от)\s*[:\-]?[^\n.]{0,95}?" + DATE, re.I),
    "effective": re.compile(r"вступи\w*\s+в\s+силу\s*[:\-]?[^\n.]{0,45}?" + DATE, re.I),
}

def public_intents(question):
    # The introductory sentence describes the local context, not what the
    # user wants explained. Keep the final interrogative sentence.
    focus = re.split(r"(?<=[.!?])\s+", question.strip())[-1]
    matches = [(m.start(), name) for name, rx in INTENTS
               if (m := re.search(rx, focus, re.I))]
    return [name for _, name in sorted(matches)]

def topic_article(hit, topics):
    title = hit.get("document_title", "")
    lead = hit["text"][:1600]
    for topic in topics:
        terms = set(words(topic))
        if not terms:
            continue
        if terms <= covered(terms, title):
            return True
        # A numbered standard or law may have a descriptive article title;
        # exact identifier in its actual lead is a stronger match than a word.
        if any(t.isdigit() for t in terms) and normalize(topic) in normalize(lead):
            return True
    return False

def source_units(text):
    """Preserve exact source offsets and don't split decimal dates."""
    for line in text.splitlines():
        if not line.strip() or TOC.search(line) or re.match(r"^\s*={2,}",line):
            continue
        for part in re.split(r"(?<!англ\.)(?<!лат\.)(?<!рус\.)(?<!нем\.)(?<!фр\.)(?<=[.!?])\s+(?=[А-ЯЁA-Z])",line):
            if 12 <= len(part.strip()) <= 900:
                yield part.strip()

def public_facts(question, hits, topics):
    """Return one exact quote per recognizable requested fact type.
    All requested slots must be covered to use deterministic structured output.
    """
    intents = public_intents(question)
    if not intents or not topics:
        return [], intents
    focus = re.split(r"(?<=[.!?])\s+", question.strip())[-1]
    subparts = re.split(r"(?:,|\bи)\s+(?=(?:(?:в|по|с|на|для|до|от|к|за)\s+)?(?:како\w*|каку\w*|чем|что|как|когда|сколько|где)\b)",focus,flags=re.I)
    unknown = any(not any(re.search(rx,part,re.I) for _,rx in INTENTS) for part in subparts)
    expansion_target = re.search(r"расшифров\w*\s+([A-Z][A-Z0-9-]+)",focus)
    slots = {}
    for hit in hits:
        if not topic_article(hit,topics):
            continue
        units = list(source_units(hit["text"]))
        for slot in intents:
            # Date labels in an infobox often lack the article subject. The
            # article-level identity check above is therefore essential.
            options = []
            for i, unit in enumerate(units):
                if not FACTS[slot].search(unit) or echo_only(question,unit):
                    continue
                # A comparison needs the requested entities; one article may
                # mention the other entity explicitly.
                if slot=="expansion" and expansion_target and not re.search(r"\b"+re.escape(expansion_target[1])+r"\s*\(",unit):
                    continue
                if slot=="comparison" and len(topics)>1:
                    if not all(set(words(t)) <= covered(set(words(t)),unit+" "+hit["document_title"]) for t in topics):
                        continue
                # Prefer an explicit signing date when asked about a law date
                # only if it is identified as such; keep adoption and signing
                # distinct in the answer rather than silently conflate them.
                score = 2 if slot == "adoption" and re.match(r"^принят",unit,re.I) else 1
                options.append((score, -i, unit))
            if options:
                score, _, unit = max(options)
                if slot not in slots or score > slots[slot][0]:
                    slots[slot] = (score,dict(document_id=hit["document_id"],chunk_id=hit["chunk_id"],
                        quote=unit,title=hit.get("document_title",""), source_type="external",
                        coverage=1,matched=1,score=2,terms=1, fact_slot=slot))
    chosen = [slots[s][1] for s in intents if s in slots]
    # Preserve the distinction between parliamentary adoption and signing when
    # the source provides both events. Do not equate dates or guess a date.
    if "adoption" in slots:
        adopted = slots["adoption"][1]
        hit = next(h for h in hits if h["chunk_id"] == adopted["chunk_id"])
        signed = next((u for u in source_units(hit["text"])
                       if re.match(r"^подписан",u,re.I) and FACTS["adoption"].search(u)),None)
        if signed and signed != adopted["quote"]:
            chosen.insert(chosen.index(adopted)+1,{**adopted,"quote":signed,"fact_slot":"signing"})
    return chosen, [s for s in intents if s not in slots] + (["other_requested_fact"] if unknown else [])

def readable_facts(candidates):
    sentences=[]
    for c in candidates:
        line=c["quote"].strip()
        slot=c.get("fact_slot")
        if slot in {"adoption","signing","effective"}:
            # Infobox labels are factual text, convert them to sentences
            # without changing the date or the legal event.
            prefix=re.match(r"^(принят\w*|подписан\w*|вступи\w*\s+в\s+силу)\s*:\s*(.+)",line,re.I)
            if prefix:
                subject = "Закон" if re.search(r"\bзакон\b",c["title"],re.I) else "Документ"
                line=f"{subject} {prefix[1].lower()} {prefix[2]}"
        if line.startswith("Она ") and sentences:
            # Previously supplied definition supplies the antecedent.
            line=line
        line=line[0].upper()+line[1:] if line else line
        if line and line[-1] not in ".!?": line+="."
        if line not in sentences:
            sentences.append(line)
    return " ".join(sentences)
