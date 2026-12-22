"""Load a Markdown CV and cut it into retrievable chunks.

Rule: one chunk per bullet or paragraph, labelled with its '## section'.
Small chunks make evidence precise ("this bullet proves Celery"),
which matters more here than long context.
"""

from __future__ import annotations

import re
from pathlib import Path

from .schemas import Chunk


def chunk_markdown(markdown: str, prefix: str = "cv") -> list[Chunk]:
    chunks: list[Chunk] = []
    section = "intro"
    buffer: list[str] = []

    def flush() -> None:
        text = " ".join(line.strip() for line in buffer).strip()
        buffer.clear()
        if len(text) >= 15:
            slug = "-".join(re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-").split("-")[:2])
            chunks.append(Chunk(id=f"{prefix}:{slug}:{len(chunks)}", section=section, text=text))

    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.startswith("#"):
            flush()
            section = line.lstrip("#").strip() or section
        elif line.lstrip().startswith(("- ", "* ")):
            flush()
            buffer.append(line.lstrip()[2:])
        elif not line.strip():
            flush()
        else:
            buffer.append(line)
    flush()
    return chunks


def load_cv(path: str | Path) -> list[Chunk]:
    path = Path(path)
    return chunk_markdown(path.read_text(encoding="utf-8"), prefix=path.stem)


def section_rank(section: str) -> int:
    """Work and projects are the strongest evidence, a plain skills list the weakest."""
    section = section.lower()
    if section.startswith(("experience", "projects")):
        return 0
    return 2 if section.startswith("skills") else 1
