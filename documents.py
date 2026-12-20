import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from docx import Document
from docx.table import Table


NUMBERED_PARAGRAPH = re.compile(r"^(\d+(?:\.\d+)*)\.\s+")
PAGE_MARKER = re.compile(r"^\[страница\s+\d+\]$", re.IGNORECASE)
MAX_CHARS = 1500


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    location: str
    text: str
    title: str = ""
    source_type: str = "local"
    url: str | None = None


def extract_chunks(source: Path | BinaryIO, doc_id: str) -> list[Chunk]:
    """Keep numbered paragraphs and their continuation lines together."""
    document = Document(str(source) if isinstance(source, Path) else source)
    chunks: list[Chunk] = []
    lines: list[str] = []
    location = "Вводная часть"
    table_number = 0
    blocks = list(document.iter_inner_content())
    title = next(
        (block.text.strip() for block in blocks if not isinstance(block, Table) and is_heading(block)),
        doc_id,
    )

    # Word distinguishes the document title from numbered section headings.
    word_title = next((block for block in blocks if not isinstance(block, Table)
                       and block.style and block.style.name in {"Title", "Название", "Заголовок"}
                       and block.text.strip()), None)
    if word_title is not None:
        title = word_title.text.strip()
        if any(block is not word_title and (isinstance(block, Table) or block.text.strip())
               for block in blocks):
            blocks.remove(word_title)

    def append_chunk(chunk_location: str, text: str) -> None:
        while text:
            cutoff = len(text)
            if cutoff > MAX_CHARS:
                cutoff = text.rfind("\n", 0, MAX_CHARS)
                if cutoff < MAX_CHARS // 2:
                    cutoff = text.rfind(" ", 0, MAX_CHARS)
                if cutoff < 1:
                    cutoff = MAX_CHARS
            part = text[:cutoff].strip()
            if part:
                chunks.append(Chunk(f"{doc_id}-{len(chunks) + 1:04d}", doc_id, chunk_location, part, title))
            text = text[cutoff:].lstrip()

    def flush_paragraphs() -> None:
        if lines:
            append_chunk(location, "\n".join(lines))
            lines.clear()

    for block in blocks:
        if isinstance(block, Table):
            flush_paragraphs()
            table_number += 1
            table_lines = []
            for row in block.rows:
                cells = [" ".join(cell.text.split()) for cell in row.cells]
                if any(cells):
                    table_lines.append(" | ".join(cells))
            if table_lines:
                append_chunk(f"Таблица {table_number}", "\n".join(table_lines))
            continue

        text = block.text.strip()
        if not text or PAGE_MARKER.fullmatch(text):
            continue

        marker = NUMBERED_PARAGRAPH.match(text)
        if marker:
            flush_paragraphs()
            location = f"п. {marker.group(1)}"
        elif is_heading(block):
            flush_paragraphs()
            location = text
        lines.append(text)

    flush_paragraphs()
    return chunks


def is_heading(paragraph) -> bool:
    return bool(paragraph.style and paragraph.style.name.startswith(("Heading ", "Заголовок ")))
