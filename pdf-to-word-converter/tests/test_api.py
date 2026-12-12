from __future__ import annotations

import io
import zipfile

from fastapi.testclient import TestClient

from app.converter import MAX_UPLOAD_BYTES
from app.main import app
from tests.test_converter import make_text_pdf


def test_convert_endpoint_returns_docx() -> None:
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    response = client.post(
        "/api/convert",
        files={"file": ("sample.pdf", io.BytesIO(make_text_pdf()), "application/pdf")},
        headers={"Origin": "http://127.0.0.1:8765"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    assert "filename*=UTF-8''sample.docx" in response.headers["content-disposition"]
    assert zipfile.is_zipfile(io.BytesIO(response.content))


def test_convert_endpoint_rejects_cross_origin_request() -> None:
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    response = client.post(
        "/api/convert",
        files={"file": ("sample.pdf", io.BytesIO(make_text_pdf()), "application/pdf")},
        headers={"Origin": "http://attacker.example"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Conversion requests must come from this app."


def test_convert_endpoint_rejects_declared_oversized_upload() -> None:
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    response = client.post(
        "/api/convert",
        headers={
            "Origin": "http://127.0.0.1:8765",
            "Content-Length": str(MAX_UPLOAD_BYTES + 2 * 1024 * 1024),
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "The PDF exceeds the 100 MB size limit."


def test_home_page_is_served_with_security_headers() -> None:
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    response = client.get("/")

    assert response.status_code == 200
    assert "PDF to Word Converter" in response.text
    assert response.headers["content-security-policy"].startswith("default-src 'self'")
    assert response.headers["x-content-type-options"] == "nosniff"
