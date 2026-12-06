from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import BinaryIO
from xml.etree import ElementTree as ET

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024
WORD_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
PACKAGE_RELATIONSHIPS_NAMESPACE = (
    "http://schemas.openxmlformats.org/package/2006/relationships"
)
CONTENT_TYPES_NAMESPACE = "http://schemas.openxmlformats.org/package/2006/content-types"
DOCUMENT_RELATIONSHIP_NAMESPACE = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
)
XML_NAMESPACE = "http://www.w3.org/XML/1998/namespace"

ET.register_namespace("w", WORD_NAMESPACE)
ET.register_namespace("r", DOCUMENT_RELATIONSHIP_NAMESPACE)
ET.register_namespace("", PACKAGE_RELATIONSHIPS_NAMESPACE)


class PdfConversionError(Exception):
    """Raised when a valid PDF cannot be converted to a DOCX."""


class InvalidPdfError(Exception):
    """Raised when the upload is not a readable, supported PDF."""


class FileTooLargeError(Exception):
    """Raised when an upload exceeds the configured size limit."""


def _safe_pdf_name(filename: str) -> str:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not name or name in {".", ".."} or "\x00" in name:
        raise InvalidPdfError("Choose a valid PDF file.")
    if not name.lower().endswith(".pdf"):
        raise InvalidPdfError("Choose a file with a .pdf extension.")
    return name


def _copy_pdf(source: BinaryIO, destination: Path) -> None:
    header = source.read(1024)
    if not header or b"%PDF-" not in header:
        raise InvalidPdfError("The selected file is not a valid PDF.")

    total_bytes = len(header)
    if total_bytes > MAX_UPLOAD_BYTES:
        raise FileTooLargeError("The PDF exceeds the 100 MB size limit.")

    with destination.open("wb") as target:
        target.write(header)
        while True:
            chunk = source.read(CHUNK_SIZE)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise FileTooLargeError("The PDF exceeds the 100 MB size limit.")
            target.write(chunk)


def _word_tag(name: str) -> str:
    return f"{{{WORD_NAMESPACE}}}{name}"


def _xml_bytes(element: ET.Element) -> bytes:
    return ET.tostring(element, encoding="utf-8", xml_declaration=True)


def _document_xml(page_texts: list[str]) -> bytes:
    document = ET.Element(_word_tag("document"))
    body = ET.SubElement(document, _word_tag("body"))

    for page_index, page_text in enumerate(page_texts):
        for line in page_text.splitlines():
            if not line.strip():
                continue
            paragraph = ET.SubElement(body, _word_tag("p"))
            run = ET.SubElement(paragraph, _word_tag("r"))
            text = ET.SubElement(run, _word_tag("t"))
            text.set(f"{{{XML_NAMESPACE}}}space", "preserve")
            text.text = line.rstrip()

        if page_index < len(page_texts) - 1:
            paragraph = ET.SubElement(body, _word_tag("p"))
            run = ET.SubElement(paragraph, _word_tag("r"))
            page_break = ET.SubElement(run, _word_tag("br"))
            page_break.set(_word_tag("type"), "page")

    section = ET.SubElement(body, _word_tag("sectPr"))
    ET.SubElement(
        section,
        _word_tag("pgSz"),
        {_word_tag("w"): "12240", _word_tag("h"): "15840"},
    )
    ET.SubElement(
        section,
        _word_tag("pgMar"),
        {
            _word_tag("top"): "1440",
            _word_tag("right"): "1440",
            _word_tag("bottom"): "1440",
            _word_tag("left"): "1440",
            _word_tag("header"): "720",
            _word_tag("footer"): "720",
            _word_tag("gutter"): "0",
        },
    )
    return _xml_bytes(document)


def _write_docx(destination: Path, page_texts: list[str]) -> None:
    content_types = ET.Element(
        f"{{{CONTENT_TYPES_NAMESPACE}}}Types",
    )
    ET.SubElement(
        content_types,
        f"{{{CONTENT_TYPES_NAMESPACE}}}Default",
        {
            "Extension": "rels",
            "ContentType": "application/vnd.openxmlformats-package.relationships+xml",
        },
    )
    ET.SubElement(
        content_types,
        f"{{{CONTENT_TYPES_NAMESPACE}}}Default",
        {"Extension": "xml", "ContentType": "application/xml"},
    )
    ET.SubElement(
        content_types,
        f"{{{CONTENT_TYPES_NAMESPACE}}}Override",
        {
            "PartName": "/word/document.xml",
            "ContentType": (
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document.main+xml"
            ),
        },
    )

    package_relationships = ET.Element(
        f"{{{PACKAGE_RELATIONSHIPS_NAMESPACE}}}Relationships"
    )
    ET.SubElement(
        package_relationships,
        f"{{{PACKAGE_RELATIONSHIPS_NAMESPACE}}}Relationship",
        {
            "Id": "rId1",
            "Type": (
                "http://schemas.openxmlformats.org/officeDocument/2006/"
                "relationships/officeDocument"
            ),
            "Target": "word/document.xml",
        },
    )

    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", _xml_bytes(content_types))
        docx.writestr("_rels/.rels", _xml_bytes(package_relationships))
        docx.writestr("word/document.xml", _document_xml(page_texts))


def convert_pdf(source: BinaryIO, filename: str) -> tuple[str, bytes]:
    """Extract editable PDF text into a DOCX and return its name and contents."""
    input_name = _safe_pdf_name(filename)
    output_name = f"{Path(input_name).stem}.docx"

    with tempfile.TemporaryDirectory(prefix="pdf-to-word-") as workspace:
        workspace_path = Path(workspace)
        input_path = workspace_path / "input.pdf"
        output_path = workspace_path / "output.docx"
        _copy_pdf(source, input_path)

        try:
            reader = PdfReader(str(input_path), strict=False)
            if reader.is_encrypted:
                raise InvalidPdfError("Password-protected PDFs are not supported.")
            if not reader.pages:
                raise InvalidPdfError("The PDF does not contain any pages.")
            page_texts = [page.extract_text() or "" for page in reader.pages]
        except (FileNotDecryptedError, PdfReadError, OSError, ValueError) as error:
            raise InvalidPdfError("The PDF is corrupt or unsupported.") from error

        page_texts = [page.strip() for page in page_texts]
        if not any(page_texts):
            raise InvalidPdfError(
                "This PDF has no extractable text. Scanned PDFs are not supported."
            )

        try:
            _write_docx(output_path, page_texts)
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            raise PdfConversionError(
                "The PDF could not be converted. Try another PDF file."
            ) from error

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise PdfConversionError("The converter did not produce a Word document.")

        return output_name, output_path.read_bytes()
