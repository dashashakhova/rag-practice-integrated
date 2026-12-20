import gzip
import io
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import numpy as np
from docx.opc.exceptions import PackageNotFoundError
from lxml.etree import XMLSyntaxError
from sklearn.feature_extraction.text import TfidfVectorizer
from zipfile import BadZipFile

from documents import Chunk, extract_chunks
from corpus_integrity import corpus_fingerprint, document_paths, read_manifest, sha256


Strategy = Literal["baseline", "final"]
SNAPSHOT = "corpus.v2.json.gz"
WORD = re.compile(r"(?u)\b[^\W_]+\b")


def normalize(text: str) -> str:
    return re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text.lower().replace("ё", "е"))


@dataclass(frozen=True)
class Match:
    chunk: Chunk
    score: float


class SearchIndex:
    def __init__(self, data_dir: Path, chunks: list[Chunk], errors: list[dict], fingerprint=None):
        if not chunks:
            raise ValueError("В корпусе не найден читаемый текст.")
        self.directory = data_dir.resolve()
        self.chunks = tuple(chunks)
        self.by_doc: dict[str, list[int]] = {}
        for i, chunk in enumerate(chunks):
            self.by_doc.setdefault(chunk.doc_id, []).append(i)
        self.errors = errors
        self.fingerprint = fingerprint
        self.document_count = len({chunk.doc_id for chunk in chunks})
        texts = [normalize(chunk.text) for chunk in chunks]
        titles = [normalize(chunk.title) for chunk in chunks]
        self.word = TfidfVectorizer(token_pattern=WORD.pattern, dtype=np.float32, sublinear_tf=True)
        self.word_matrix = self.word.fit_transform([f"{text} {title}" for text, title in zip(texts, titles)])
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32, sublinear_tf=True)
        self.char_matrix = self.char.fit_transform(texts)
        self.title_matrix = self.word.transform(titles)

    @classmethod
    def build(cls, data_dir: Path) -> "SearchIndex":
        if not data_dir.is_dir():
            raise ValueError(f"Каталог документов не найден: {data_dir}")
        chunks = []
        errors = []
        seen = set()
        manifest = read_manifest(data_dir)
        fingerprint = corpus_fingerprint(data_dir)
        present = set()
        for path in document_paths(data_dir):
            present.add(path.stem)
            if path.stem in seen:
                errors.append({"file": path.name, "error": "Повтор идентификатора документа"})
                continue
            try:
                raw = path.read_bytes()
                actual = sha256(raw)
                if actual != fingerprint["documents"][path.name]:
                    raise ValueError("Файл изменился во время индексации")
                if manifest is not None:
                    if path.stem not in manifest:
                        raise ValueError("Документ отсутствует в manifest.jsonl")
                    if manifest[path.stem] and manifest[path.stem] != actual:
                        raise ValueError("SHA256 mismatch")
                document_chunks = extract_chunks(io.BytesIO(raw), path.stem)
                if not document_chunks:
                    raise ValueError("Пустой документ")
            except (OSError, ValueError, TypeError, KeyError, PackageNotFoundError, BadZipFile, XMLSyntaxError) as exc:
                errors.append({"file": path.name, "error": str(exc)})
                continue
            seen.add(path.stem)
            chunks.extend(document_chunks)
        if manifest is not None:
            errors.extend({"file": f"{doc_id}.docx", "error": "Документ из manifest отсутствует"}
                          for doc_id in sorted(set(manifest) - present))
        if fingerprint != corpus_fingerprint(data_dir):
            raise ValueError("Корпус изменился во время индексации")
        return cls(data_dir, chunks, errors, fingerprint)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=index_dir, delete=False) as temporary:
            path = Path(temporary.name)
        try:
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                json.dump(
                    {"directory": str(self.directory), "chunks": [asdict(chunk) for chunk in self.chunks], "errors": self.errors, "fingerprint": self.fingerprint},
                    stream, ensure_ascii=False,
                )
            os.replace(path, index_dir / SNAPSHOT)
        finally:
            path.unlink(missing_ok=True)

    @classmethod
    def load(cls, data_dir: Path, index_dir: Path) -> "SearchIndex | None":
        path = index_dir / SNAPSHOT
        if not path.is_file():
            return None
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            saved = json.load(stream)
        if Path(saved["directory"]) != data_dir.resolve():
            return None
        fingerprint = saved.get("fingerprint")
        # A previous v2 snapshot was not verified against the files. Reindex.
        if fingerprint is None or fingerprint != corpus_fingerprint(data_dir):
            return None
        return cls(data_dir, [Chunk(**chunk) for chunk in saved["chunks"]], saved["errors"], fingerprint)

    def search(self, question: str, top_k: int, strategy: Strategy) -> tuple[list[Match], list[Match]]:
        question = normalize(question)
        words = self.word.transform([question])
        scores = (self.word_matrix @ words.T).toarray().ravel()
        if strategy == "final":
            chars = self.char.transform([question])
            similar_chars = (self.char_matrix @ chars.T).toarray().ravel()
            similar_titles = (self.title_matrix @ words.T).toarray().ravel()
            scores = 0.52 * scores + 0.40 * similar_chars + 0.08 * similar_titles

        ranked = np.argsort(-scores, kind="stable")
        retrieved = []
        seen = set()
        for index in ranked:
            chunk = self.chunks[index]
            if chunk.doc_id not in seen:
                retrieved.append(Match(chunk, float(scores[index])))
                seen.add(chunk.doc_id)
            if len(retrieved) == top_k:
                break

        best = [int(index) for index in ranked[:12] if scores[index] > 0]
        if strategy == "final":
            anchors = []
            documents = set()
            for index in ranked:
                if scores[index] <= 0:
                    break
                doc_id = self.chunks[index].doc_id
                if doc_id not in documents:
                    documents.add(doc_id)
                    anchors.append(int(index))
                if len(anchors) == 5:
                    break
            best = self._context_order(question, anchors, best, scores)
        context = [Match(self.chunks[index], float(scores[index])) for index in best[:14]]
        return retrieved, context

    def _context_order(self, question, anchors, ranked, scores):
        if not anchors:
            return []
        # A quoted object name belongs to its document, even when another
        # document uses the exact words of the question in a section heading.
        terms = set(WORD.findall(question))
        named = [i for i in anchors if any(
            name.strip() in question for name in re.findall(
                r'[«"“]([^»"”]+)[»"”]', normalize(self.chunks[i].title)
            ) if len(name.strip()) >= 3
        )]
        first = named[0] if named else anchors[0]
        group = self.by_doc[self.chunks[first].doc_id]
        short = sum(len(self.chunks[j].text) for j in group) <= 1600
        if short and (named or all(
            sum(len(self.chunks[j].text) for j in self.by_doc[self.chunks[i].doc_id]) <= 1600
            for i in anchors[:2]
        )):
            selected = named or [first]
            if terms.intersection({"и", "или", "сравни", "между", "отличается"}):
                for i in anchors:
                    title_terms = set(WORD.findall(normalize(self.chunks[i].title)))
                    if (i not in selected and scores[i] >= scores[first] * .55
                            and any(len(t) >= 4 for t in title_terms & terms)):
                        selected.append(i)
            # Prioritize the best passage of each subject, then complete its
            # short policy in reading order, including low-overlap exceptions.
            order = list(selected)
            for i in selected:
                order.extend(self.by_doc[self.chunks[i].doc_id])
            return list(dict.fromkeys(order))

        # Rerank the contents of whole candidate documents. The highest
        # cosine match is often just a table of contents or a short heading.
        stems = [t[:5] for t in WORD.findall(question) if len(t) >= 4]
        pairs = set(zip(stems, stems[1:]))
        keywords = set(stems)

        temporal = re.search(r"срок|сколько|дн[ияе]|когда|времен|периодич", question)
        quantitative = re.search(r"требован|лимит|размер|количеств|миним|максим", question)
        negative = re.search(r"не могут|запрещ|нельзя|исключен", question)

        def evidence(i):
            text = normalize(self.chunks[i].text)
            tokens = [t[:5] for t in WORD.findall(text) if len(t) >= 4]
            hits = len(keywords.intersection(tokens))
            adjacent = len(pairs.intersection(zip(tokens, tokens[1:])))
            value = hits + adjacent + scores[i] * 6
            if hits >= 2:
                if temporal and re.search(r"\d+\s*(?:рабоч\w* |календар\w* )?(?:дн|день|час|минут|месяц|лет|год)|в течение \d", text):
                    value += 5
                if quantitative:
                    value += min(6, 2 * len(re.findall(r"не менее|не более|не превыш|не ниже", text)))
                if negative and re.search(r"не могут|запрещ|не допуск|исключен", text):
                    value += 4
            if len(text) < 80 or "....." in text:
                value *= .65
            return value

        # A uniquely named regulation constrains the scope. Read the section
        # around the matching clause in order, including preceding conditions.
        def title_hits(i):
            title = normalize(self.chunks[i].title)
            return len(keywords.intersection(t[:5] for t in WORD.findall(title)))

        focused = sorted(anchors, key=title_hits, reverse=True)
        if (len(focused) > 1 and title_hits(focused[0]) >= 3
                and title_hits(focused[0]) >= title_hits(focused[1]) + 2
                and not re.search(r"сравн|между|изменени|и по |и приказ", question)):
            anchor = focused[0]
            group = self.by_doc[self.chunks[anchor].doc_id]
            pos = group.index(anchor)
            nearby = group[max(0, pos-3):pos+5]
            return list(dict.fromkeys([anchor] + nearby + sorted(group, key=evidence, reverse=True)[:5]))

        # A glossary that explicitly defines all requested terms takes
        # precedence over incidental mentions in a different policy.
        if re.search(r"разниц|отлич|означа|определен|что такое", question):
            quoted = [word[:5] for word in re.findall(r'[«"“](\w{4,})', question)]
            for anchor in anchors:
                group = self.by_doc[self.chunks[anchor].doc_id]
                for pos, i in enumerate(group):
                    text = normalize(self.chunks[i].text)
                    if ("определения" in text[:100] and quoted
                            and all(stem in text for stem in quoted)):
                        return group[max(0, pos):pos + 2]

        groups = []
        for anchor in anchors:
            indices = self.by_doc[self.chunks[anchor].doc_id]
            top = sorted(indices, key=evidence, reverse=True)[:4]
            groups.append(top)
        groups.sort(key=lambda g: evidence(g[0]), reverse=True)
        order = []
        def add_pair(i):
            order.append(i)
            if i+1 < len(self.chunks) and self.chunks[i+1].doc_id == self.chunks[i].doc_id:
                order.append(i+1)

        for group in groups[:2]:
            i = group[0]
            if len(group) > 1 and len(self.chunks[i].text) > 1100:
                # In large OCR blocks the next block can be an unrelated
                # row. Prefer the second best hit when it is much stronger.
                j = group[1]
                if i+1 >= len(self.chunks) or self.chunks[i+1].doc_id != self.chunks[i].doc_id or evidence(j) > 1.5 * evidence(i+1):
                    order.extend([i, j])
                    continue
            add_pair(i)
        for i in anchors[:2]:
            add_pair(i)
        order.extend(g[0] for g in groups[2:])
        order.extend(sorted((i for g in groups for i in g[1:]), key=evidence, reverse=True))
        return list(dict.fromkeys(order + ranked))
