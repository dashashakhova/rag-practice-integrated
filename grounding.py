"""Conservative literal-value checks: not an entailment or completeness model.

Only explicit quantities with recognized units and clock times are compared.
References, wording, units conversions other than ruble scale, negation, and
relations between facts still require evidence review.
"""
import re
from decimal import Decimal
from collections.abc import Iterable

NUMBER = r"(?<![\w/.])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[,.]\d+)?"
UNIT_PATTERNS = {
    "people": r"человек(?:а|ов)?|чел\.",
    "day": r"дн(?:я|ей|и)|день|сут(?:ки|ок)",
    "hour": r"час(?:а|ов)?",
    "minute": r"минут(?:а|ы|у)?|мин\.",
    "week": r"недел(?:я|и|ь|ю)",
    "month": r"месяц(?:а|ев)?",
    "year": r"год(?:а|ов)?|лет",
    "percent": r"%|процент(?:а|ов)?",
    "ruble": r"руб(?:лей|ля|ль|\.)|₽",
    "character": r"символ(?:а|ов)?",
    "microphone": r"микрофон(?:а|ов)?",
}
UNITS = "|".join(f"(?P<{key}>{pattern})" for key, pattern in UNIT_PATTERNS.items())
# Deliberately omit number-without-unit and ordinal paragraph/date numbers.
QUANTITY = re.compile(
    rf"(?P<value>{NUMBER})(?:-(?:ти|х|и|го))?\s*(?:\([а-яё -]{{1,30}}\)\s*)?(?P<scale>тыс(?:яч[аиу]?|\.)?|млн\.?)?\s*"
    rf"(?P<qualifier>рабоч(?:их|его|ий|ие)|календарн(?:ых|ого|ый|ые))?\s*"
    rf"(?:{UNITS})(?![\w])", re.I
)
CLOCK = re.compile(r"(?<![\d.])(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)")
# Dotted clock times in sources are a permissible formatting variant. They are
# not extracted as claims, since dates and decimals can use the same notation.
SOURCE_CLOCK = re.compile(r"(?<![\d.-])(?:[01]?\d|2[0-3])[:.\-][0-5]\d(?![\d.-])")


FULL_DATE = re.compile(r"(?<!\d)\d{1,2}(?:[./-]\d{1,2}[./-]|\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+)\d{4}(?!\d)", re.I)


def quantities(text: str):
    for match in QUANTITY.finditer(FULL_DATE.sub(" ", text)):
        unit = next(k for k in UNIT_PATTERNS if match[k] is not None)
        value = Decimal(re.sub(r"\s", "", match["value"]).replace(",", "."))
        scale = (match["scale"] or "").lower()
        if scale:
            if unit != "ruble":
                continue
            value *= 1000000 if scale.startswith("млн") else 1000
        # A qualification omitted from an answer is not tested for completeness.
        qualifier = (match["qualifier"] or "").lower()
        qualifier = "work" if qualifier.startswith("рабоч") else "calendar" if qualifier else ""
        yield (unit, value, qualifier)


def clock_values(text: str, *, source: bool = False):
    pattern = SOURCE_CLOCK if source else CLOCK
    return {tuple(int(v) for v in re.split(r"[:.\-]", m.group())) for m in pattern.finditer(text)}


def unsupported_literals(answer: str, cited_texts: Iterable[str]) -> list[str]:
    """Return labels for explicit values not present in the cited context."""
    texts = list(cited_texts)
    evidence = {item for text in texts for item in quantities(text)}
    times = set().union(*(clock_values(text, source=True) for text in texts))
    unsupported = []
    for unit, value, qualifier in quantities(answer):
        if not any(u == unit and v == value and (not qualifier or q == qualifier)
                   for u, v, q in evidence):
            unsupported.append(f"{unit}:{value}" + (f":{qualifier}" if qualifier else ""))
    for hours, minutes in sorted(clock_values(answer) - times):
        unsupported.append(f"clock:{hours:02d}:{minutes:02d}")
    return sorted(set(unsupported))
