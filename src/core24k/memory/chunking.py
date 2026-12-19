"""Bounded, source-aware text chunking for retrieval ingestion."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re


@dataclass(frozen=True)
class SourceChunk:
    index: int
    start_char: int
    end_char: int
    content: str
    content_sha256: str


def chunk_source_text(
    content: str, *, max_chars: int = 1800, overlap_chars: int = 180,
) -> tuple[SourceChunk, ...]:
    """Split text into bounded overlapping chunks while preferring natural boundaries."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("source content must be non-empty")
    if len(content) > 50000:
        raise ValueError("source content exceeds 50000 characters")
    if type(max_chars) is not int or not 256 <= max_chars <= 8000:
        raise ValueError("max_chars must be an integer in [256, 8000]")
    if type(overlap_chars) is not int or not 0 <= overlap_chars < max_chars // 2:
        raise ValueError("overlap_chars must be non-negative and less than half max_chars")

    text = content.strip()
    base_offset = len(content) - len(content.lstrip())
    chunks: list[SourceChunk] = []
    start = 0
    boundary_pattern = re.compile(r"(?:\n\s*\n|[.!?。！？](?:[\"'”’)]*)\s+)")
    while start < len(text):
        hard_end = min(len(text), start + max_chars)
        end = hard_end
        if hard_end < len(text):
            window = text[start:hard_end]
            lower_bound = max(1, int(max_chars * 0.65))
            boundaries = [match.end() for match in boundary_pattern.finditer(window)
                          if match.end() >= lower_bound]
            if boundaries:
                end = start + boundaries[-1]
            else:
                whitespace = window.rfind(" ")
                if whitespace >= lower_bound:
                    end = start + whitespace
        raw = text[start:end]
        chunk_text = raw.strip()
        if not chunk_text:
            raise ValueError("chunker encountered an empty segment")
        actual_start = base_offset + start + len(raw) - len(raw.lstrip())
        actual_end = actual_start + len(chunk_text)
        digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
        chunks.append(SourceChunk(
            index=len(chunks), start_char=actual_start, end_char=actual_end,
            content=chunk_text, content_sha256=digest,
        ))
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap_chars)
        while next_start < end and text[next_start].isspace():
            next_start += 1
        start = next_start
    return tuple(chunks)
