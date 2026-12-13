"""Structure-aware chunking: split on headings/paragraphs first,
fall back to sentence windows, keep overlap for context continuity."""
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str
    index: int


def chunk_text(text: str, source: str, max_chars: int = 1200,
               overlap_chars: int = 150) -> list[Chunk]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            # long paragraph: hard-split with overlap
            while len(para) > max_chars:
                chunks.append(para[:max_chars])
                para = para[max_chars - overlap_chars:]
            current = para
    if current:
        chunks.append(current)
    return [Chunk(text=c, source=source, index=i) for i, c in enumerate(chunks)]
