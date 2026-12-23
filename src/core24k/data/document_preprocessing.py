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
import stat
import zipfile
import xml.etree.ElementTree as ET

MAX_BYTES: Final = 100 * 1024 * 1024
MAX_TEXT_CHARS: Final = 2_000_000
MAX_PDF_PAGES: Final = 500
MAX_DOCX_ENTRIES: Final = 2_000
MAX_DOCX_UNCOMPRESSED: Final = 200 * 1024 * 1024
MAX_XML_BYTES: Final = 16 * 1024 * 1024
MAX_ENTRY_COMPRESSION_RATIO: Final = 200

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
                if (
                    "\x00" in item.filename
                    or "\\" in item.filename
                    or item.filename.startswith("/")
                    or ".." in item.filename.split("/")
                ):
                    raise ValueError("DOCX archive contains an unsafe entry path")
                if item.filename in names:
                    raise ValueError("DOCX archive contains duplicate entry names")
                names.add(item.filename)
                total += item.file_size
                if total > MAX_DOCX_UNCOMPRESSED or item.file_size > MAX_XML_BYTES:
                    raise ValueError("DOCX archive exceeds uncompressed size limits")
                if item.flag_bits & 0x1:
                    raise ValueError("encrypted DOCX entries are not supported")
                mode = item.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise ValueError("DOCX archive symbolic links are not supported")
                if item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ValueError("DOCX archive uses an unsupported compression method")
                if item.file_size and (
                    item.compress_size == 0
                    or item.file_size > item.compress_size * MAX_ENTRY_COMPRESSION_RATIO
                ):
                    raise ValueError("DOCX archive entry exceeds the compression-ratio limit")
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise ValueError("DOCX package is missing required content or document parts")
            # Verify CRCs for every bounded ZIP member before trusting the main XML part.
            corrupt_member = archive.testzip()
            if corrupt_member is not None:
                raise ValueError("DOCX archive contains a corrupted member")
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
    total_chars = 0
    for paragraph in root.iter(ns + "p"):
        chunks = [node.text or "" for node in paragraph.iter(ns + "t")]
        line = "".join(chunks).strip()
        if line:
            total_chars += len(line) + 1
            if total_chars > MAX_TEXT_CHARS:
                raise ValueError("DOCX text exceeds the extraction character budget")
            paragraphs.append(line)
    return "\n".join(paragraphs)


def extract_document(data: bytes, mime_type: str) -> ExtractedDocument:
    """Extract text from one bounded in-memory document; never opens a path or URL."""
    if type(data) is not bytes or not data or len(data) > MAX_BYTES:
        raise ValueError("document must be non-empty bytes within the 100 MiB limit")
    if not isinstance(mime_type, str) or mime_type not in SUPPORTED:
        raise ValueError("unsupported document MIME type")
    if mime_type in {"text/plain", "text/markdown"} and bytes([0]) in data:
        raise ValueError("text documents must not contain binary NUL bytes")
    if mime_type == "application/pdf" and data[:1024].find(b"%PDF-") < 0:
        raise ValueError("PDF MIME type does not match the document signature")
    if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document" and not data.startswith(bytes([80, 75, 3, 4])):
        raise ValueError("DOCX MIME type does not match the ZIP container signature")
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
            total_chars = 0
            for page in reader.pages:
                value = page.extract_text(extraction_mode="plain") or ""
                total_chars += len(value) + 2
                if total_chars > MAX_TEXT_CHARS:
                    raise ValueError("PDF text exceeds the extraction character budget")
                pieces.append(value)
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
