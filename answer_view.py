"""Present the supported answer and verbatim excerpts without another model call."""
import re
from cpu_evidence import covered, words

OPTION = re.compile(r'в разделе\s+«([^»]+)»\s+пункт\s+«([^»]+)»', re.I)
SPLIT = re.compile(r'(?:[➢•●]|(?<=[.!?])\s+(?=[А-ЯЁA-Z])|\n(?=\d+\.\s))')


def compact(text):
    return " ".join(text.split())


def relevant(question, text):
    terms = set(words(question))
    pieces = [p.strip() for p in SPLIT.split(text) if p.strip()]
    usable = [p for p in pieces if len(words(p)) >= 3 and '.....' not in p and not p.endswith('?')]
    def score(p):
        return (len(covered(terms, p)), int(bool(re.search(r'\d', p)) and
                bool(re.search('сколько|врем|срок|когда', question.lower()))), -len(p))
    best = max(usable or pieces or [text], key=score)
    # Drop a short numbered heading only when a substantive sentence follows.
    heading = re.match(r'^\d+\. [^\n]{1,70}\n(.+)$', best, re.S)
    if heading and len(words(heading[1])) >= 4:
        return heading[1]
    return best


# Restrict changes to presentation fields. The answer and exact source text
# continue to be returned unmodified by the API.
ABBREVIATION = re.compile(r"(?:\b(?:англ|лат|рус|фр|нем|г|гг|им|проф|рис|см|стр|п|ч|ст|прил|т|отв)\.|\b[тТ]\.\s*[едкп]\.)$", re.I)
GENERIC_LABEL = re.compile(r"^\s*(?:краткий\s+ответ|подробный\s+ответ|ответ)\s*:\s*",re.I)

def first_complete_sentence(text):
    text = text.strip()
    for boundary in re.finditer(r"[.!?](?=\s|$)", text):
        prefix = text[:boundary.end()]
        # Avoid splitting an abbreviation or a parenthesized expansion.
        if ABBREVIATION.search(prefix) or prefix.count("(")>prefix.count(")") or prefix.count("«")>prefix.count("»"):
            continue
        if boundary.group()=="." and re.search(r"\b[А-ЯЁA-Z]\.$",prefix):
            continue
        return prefix.strip()
    return text


def model_display(question, answer):
    full = GENERIC_LABEL.sub("",answer, count=1).strip() or answer.strip()
    lines = [line.strip() for line in full.splitlines() if line.strip()]
    numbered = [re.sub(r"^\d+[.)]\s*","",line) for line in lines if re.match(r"^\d+[.)]\s+",line)]
    if numbered and (GENERIC_LABEL.match(answer) or len(numbered)>1):
        content = max(numbered, key=lambda x: (len(covered(set(words(question)), x)), len(words(x))))
        short = first_complete_sentence(content)
    else:
        short = first_complete_sentence(lines[0] if lines else full)
    return short or full,full


def present(question, answer, citations, engine):
    for item in citations:
        if item.get("quote"):
            continue
        raw = answer if engine == 'cpu_selector' and answer in item['excerpt'] else item['excerpt']
        span = relevant(question, raw)
        if span in raw and len(span) < len(item['excerpt']) and engine != 'llm':
            item['quote'] = span
    # Keep the complete model answer for evaluation, even on multi-part queries.
    if engine == 'cpu_procedure':
        full = answer
        lines = [line.strip() for line in full.splitlines() if line.strip()]
        terms = set(words(question))
        short = max(enumerate(lines), key=lambda x: (
            len(covered(terms, x[1])), len(set(words(x[1]))), x[0]
        ))[1] if lines else full
    elif engine == 'llm':
        short, full = model_display(question, answer)
    else:
        excerpts = [answer] if engine == 'cpu_selector' else [s['excerpt'] for s in citations]
        best = relevant(question, '\n➢'.join(excerpts))
        short = compact(best).rstrip(':')
        full = short
        options = OPTION.findall(short)
        if len(options) == 1 and not re.search(r'\b(?:не|нельзя|запрещено)\b', short, re.I):
            label, value = options[0]
            if covered(set(words(question)), label) and not re.search(r'\b(?:как|где|почему|и)\b', question, re.I):
                short = f'{label} — {value}.'
                full = f'В разделе «{label}» выберите «{value}».'
                tab = re.search(r'во? вкладку «([^»]+)»', compact(best), re.I)
                if tab:
                    full = f'На вкладке «{tab[1]}» выберите «{value}» в разделе «{label}».'
                if re.search(r'нажимаем кнопку «Сохранить»', best, re.I):
                    full += ' Нажмите «Сохранить».'
        if full == short:
            full = '\n\n'.join(dict.fromkeys(compact(x) for x in excerpts))
    return {'short_answer': short, 'detailed_answer': full}
