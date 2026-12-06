from __future__ import annotations

import os
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.converter import (
    MAX_UPLOAD_BYTES,
    FileTooLargeError,
    InvalidPdfError,
    PdfConversionError,
    convert_pdf,
)

STATIC_DIR = Path(__file__).parent / "static"
DOCX_MEDIA_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if os.environ.get("PDF_TO_WORD_OPEN_BROWSER") == "1":
        threading.Timer(
            0.8, webbrowser.open, args=("http://127.0.0.1:8765",)
        ).start()
    yield


app = FastAPI(
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost"],
)


@app.middleware("http")
async def require_same_origin_for_api(request: Request, call_next):
    if request.url.path == "/api/convert" and request.method == "POST":
        host = request.headers.get("host", "")
        origin = request.headers.get("origin", "")
        if not host or origin != f"{request.url.scheme}://{host}":
            return JSONResponse(
                status_code=403,
                content={"detail": "Conversion requests must come from this app."},
            )
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                request_size = int(content_length)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "The upload size could not be validated."},
                )
            if request_size > MAX_UPLOAD_BYTES + 1024 * 1024:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "The PDF exceeds the 100 MB size limit."},
                )
    return await call_next(request)


@app.middleware("http")
async def add_browser_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; connect-src 'self'; img-src 'self' data:; "
        "style-src 'self'; script-src 'self'; object-src 'none'; "
        "base-uri 'none'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/convert")
async def convert(file: UploadFile = File(...)) -> Response:
    try:
        output_name, contents = await run_in_threadpool(
            convert_pdf, file.file, file.filename or ""
        )
    except InvalidPdfError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except PdfConversionError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        await file.close()

    return Response(
        content=contents,
        media_type=DOCX_MEDIA_TYPE,
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(output_name)}"
        },
    )


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
