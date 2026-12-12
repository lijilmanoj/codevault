from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from app import converter
from app.converter import FileTooLargeError, InvalidPdfError, convert_pdf


def make_text_pdf(text: str = "Locally converted document") -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode("ascii"))
        pdf.extend(body)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def test_converts_pdf_and_removes_temporary_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspaces: list[Path] = []
    original_temporary_directory = tempfile.TemporaryDirectory

    def tracked_temporary_directory(*args, **kwargs):
        temporary_directory = original_temporary_directory(
            *args, dir=tmp_path, **kwargs
        )
        workspaces.append(Path(temporary_directory.name))
        return temporary_directory

    monkeypatch.setattr(converter.tempfile, "TemporaryDirectory", tracked_temporary_directory)

    filename, contents = convert_pdf(io.BytesIO(make_text_pdf()), "report.pdf")

    assert filename == "report.docx"
    assert zipfile.is_zipfile(io.BytesIO(contents))
    with zipfile.ZipFile(io.BytesIO(contents)) as converted_document:
        document_xml = ET.fromstring(converted_document.read("word/document.xml"))
        assert "[Content_Types].xml" in converted_document.namelist()
    text = "".join(
        element.text or ""
        for element in document_xml.iter(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
        )
    )
    assert "Locally converted document" in text
    assert len(workspaces) == 1
    assert not workspaces[0].exists()


def test_rejects_non_pdf_extension() -> None:
    with pytest.raises(InvalidPdfError, match="\\.pdf"):
        convert_pdf(io.BytesIO(b"%PDF-1.7"), "report.txt")


def test_hidden_pdf_filename_gets_a_matching_word_filename() -> None:
    filename, _ = convert_pdf(io.BytesIO(make_text_pdf()), ".pdf")

    assert filename == ".pdf.docx"


def test_rejects_invalid_pdf_content() -> None:
    with pytest.raises(InvalidPdfError, match="not a valid PDF"):
        convert_pdf(io.BytesIO(b"not a pdf"), "report.pdf")


def test_removes_temporary_workspace_after_invalid_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspaces: list[Path] = []
    original_temporary_directory = tempfile.TemporaryDirectory

    def tracked_temporary_directory(*args, **kwargs):
        temporary_directory = original_temporary_directory(
            *args, dir=tmp_path, **kwargs
        )
        workspaces.append(Path(temporary_directory.name))
        return temporary_directory

    monkeypatch.setattr(converter.tempfile, "TemporaryDirectory", tracked_temporary_directory)

    with pytest.raises(InvalidPdfError):
        convert_pdf(io.BytesIO(b"%PDF-1.7 broken"), "broken.pdf")

    assert len(workspaces) == 1
    assert not workspaces[0].exists()


def test_rejects_upload_over_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(converter, "MAX_UPLOAD_BYTES", 8)

    with pytest.raises(FileTooLargeError, match="size limit"):
        convert_pdf(io.BytesIO(b"%PDF-1.7" + b"x" * 10), "large.pdf")


def test_document_xml_keeps_page_break_between_pages() -> None:
    document_xml = ET.fromstring(converter._document_xml(["First page", "Second page"]))
    page_breaks = list(
        document_xml.iter(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br"
        )
    )

    assert len(page_breaks) == 1
    assert page_breaks[0].attrib[
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type"
    ] == "page"
