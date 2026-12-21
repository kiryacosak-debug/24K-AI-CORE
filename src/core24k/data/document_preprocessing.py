"""Bounded, local-only extraction for rights-cleared text/PDF/DOCX inputs.

No URLs, filesystem paths, macros, embedded objects or external relationships are
resolved. The caller remains responsible for tenant authorization and provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from typing import Final
import re
import zipfile
import xml.etree.ElementTree as ET

MAX_BYTES: Final = 100 * 1024 * 1024
MAX_TEXT_CHARS: Final = 2_000_000
MAX_PDF_PAGES: Final = 500
MAX_DOCX_ENTRIES: Final = 2_000
MAX_DOCX_UNCOMPRESSED: Final = 200 * 1024 * 1024
MAX_XML_BYTES: Final = 16 * 1024 * 1024

SUPPORTED = {
    "text/plain", "text/markdown", "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    mime_type: str
    sha256: str
    source_bytes: int
    page_count: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip() or len(self.text) > MAX_TEXT_CHARS:
            raise ValueError("extracted text must be non-empty and within the character budget")
        if self.mime_type not in SUPPORTED:
            raise ValueError("unsupported extracted document MIME type")
        if not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError("document digest must be lowercase SHA-256")
        if type(self.source_bytes) is not int or not 1 <= self.source_bytes <= MAX_BYTES:
            raise ValueError("source byte count is outside the document budget")
        if self.page_count is not None and (type(self.page_count) is not int or not 1 <= self.page_count <= MAX_PDF_PAGES):
            raise ValueError("page count is outside the PDF page budget")


def _normalize(text: str) -> str:
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{4,}", "\n\n\n", text).strip()
    if not text:
        raise ValueError("document contains no extractable text")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError("document text exceeds the extraction character budget")
    return text


def _extract_docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_DOCX_ENTRIES:
                raise ValueError("DOCX archive contains too many entries")
            total = 0
            names = set()
            for item in entries:
                if item.filename.startswith(("/", "\\")) or ".." in item.filename.split("/"):
                    raise ValueError("DOCX archive contains an unsafe entry path")
                if item.filename in names:
                    raise ValueError("DOCX archive contains duplicate entry names")
                names.add(item.filename)
                total += item.file_size
                if total > MAX_DOCX_UNCOMPRESSED or item.file_size > MAX_XML_BYTES:
                    raise ValueError("DOCX archive exceeds uncompressed size limits")
                if item.flag_bits & 0x1:
                    raise ValueError("encrypted DOCX entries are not supported")
            if "word/document.xml" not in names:
                raise ValueError("DOCX main document part is missing")
            xml = archive.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise ValueError("DOCX container is malformed") from exc
    if len(xml) > MAX_XML_BYTES or b"<!DOCTYPE" in xml.upper() or b"<!ENTITY" in xml.upper():
        raise ValueError("DOCX XML exceeds limits or contains forbidden declarations")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError("DOCX document XML is malformed") from exc
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for paragraph in root.iter(ns + "p"):
        chunks = [node.text or "" for node in paragraph.iter(ns + "t")]
        line = "".join(chunks).strip()
        if line:
            paragraphs.append(line)
            if sum(map(len, paragraphs)) > MAX_TEXT_CHARS:
                raise ValueError("DOCX text exceeds the extraction character budget")
    return "\n".join(paragraphs)


def extract_document(data: bytes, mime_type: str) -> ExtractedDocument:
    """Extract text from one bounded in-memory document; never opens a path or URL."""
    if type(data) is not bytes or not data or len(data) > MAX_BYTES:
        raise ValueError("document must be non-empty bytes within the 100 MiB limit")
    if mime_type not in SUPPORTED:
        raise ValueError("unsupported document MIME type")
    digest = sha256(data).hexdigest()
    page_count = None
    if mime_type in {"text/plain", "text/markdown"}:
        try:
            extracted = data.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError("text documents must use valid UTF-8") from exc
    elif mime_type == "application/pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF extraction requires the optional pypdf dependency") from exc
        try:
            reader = PdfReader(BytesIO(data), strict=True)
            if reader.is_encrypted:
                raise ValueError("encrypted PDFs are not supported")
            page_count = len(reader.pages)
            if not 1 <= page_count <= MAX_PDF_PAGES:
                raise ValueError("PDF page count is outside the extraction budget")
            pieces = []
            for page in reader.pages:
                value = page.extract_text(extraction_mode="plain") or ""
                pieces.append(value)
                if sum(map(len, pieces)) > MAX_TEXT_CHARS:
                    raise ValueError("PDF text exceeds the extraction character budget")
            extracted = "\n\n".join(pieces)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("PDF is malformed or could not be safely extracted") from exc
    else:
        extracted = _extract_docx(data)
    return ExtractedDocument(
        text=_normalize(extracted), mime_type=mime_type, sha256=digest,
        source_bytes=len(data), page_count=page_count,
    )
