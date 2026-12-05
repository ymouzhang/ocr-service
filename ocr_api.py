"""仅对外暴露 POST /v1/ocr 的文档识别 HTTP 接口。"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextlib
import logging
import os
from time import monotonic
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from paddlex.inference.serving.infra.utils import ImageTooLargeError, file_to_images
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

LOGGER = logging.getLogger("ocr_service")
READ_CHUNK_BYTES = 1024 * 1024
IMAGE_MAGIC_PREFIXES = (
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"\xff\xd8\xff",  # JPEG
    b"GIF87a",
    b"GIF89a",
    b"BM",  # BMP
    b"II\x2a\x00",  # TIFF little-endian
    b"MM\x00\x2a",  # TIFF big-endian
)


class OcrBlock(BaseModel):
    label: str
    text: str
    bbox: tuple[int, int, int, int]


class OcrPage(BaseModel):
    number: int
    width: int
    height: int
    markdown: str
    blocks: list[OcrBlock]


class OcrDocument(BaseModel):
    request_id: str
    page_count: int
    pages: list[OcrPage]


class OcrError(BaseModel):
    request_id: str
    detail: str


class SerialPipelineRunner:
    """在固定单工作线程中串行调用 PaddleX 产线，满足 Paddle 线程亲和要求。"""

    def __init__(self, pipeline: Any) -> None:
        self._pipeline = pipeline
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr-worker")
        self._closed = False

    def _predict_sync(self, images: list[Any]) -> list[Any]:
        output: list[Any] = []
        with contextlib.closing(self._pipeline.predict(images)) as iterator:
            for item in iterator:
                if isinstance(item, dict) and set(item.keys()) == {"error"} and isinstance(item["error"], str):
                    raise RuntimeError(item["error"])
                output.append(item)
        return output

    async def infer(self, images: list[Any]) -> list[Any]:
        if self._closed:
            raise RuntimeError("识别引擎已关闭。")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._predict_sync, images)

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._executor.shutdown, True)


def _positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是正整数，当前值：{raw!r}") from exc
    if value < 1:
        raise ValueError(f"环境变量 {name} 必须大于 0，当前值：{value}")
    return value


def _detect_file_kind(data: bytes) -> str:
    if data.startswith(IMAGE_MAGIC_PREFIXES):
        return "IMAGE"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "IMAGE"
    if b"%PDF-" in data[:1024]:
        return "PDF"
    return "IMAGE"


def _read_bounded_bytes(upload: Any, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            max_mb = max_bytes // (1024 * 1024)
            raise HTTPException(413, f"上传文件超过 {max_mb} MB 上限。")
        chunks.append(chunk)
    return b"".join(chunks)


def read_pages(upload: Any, *, max_upload_bytes: int, max_pages: int) -> list[Any]:
    data = _read_bounded_bytes(upload, max_upload_bytes)
    if not data:
        raise HTTPException(422, "上传的文件为空。")
    kind = _detect_file_kind(data)
    try:
        images, _ = file_to_images(data, kind, max_num_imgs=max_pages + 1)
    except ImageTooLargeError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(422, "无法解码文件，请上传可读取的图片或 PDF。") from exc
    if not images:
        raise HTTPException(422, "文件没有可识别的页面。")
    if len(images) > max_pages:
        raise HTTPException(422, f"文档页数超过上限（单次最多 {max_pages} 页）。")
    return images


def document_result(results: list[Any], request_id: str) -> OcrDocument:
    pages = [
        OcrPage(
            number=number,
            width=result["width"],
            height=result["height"],
            markdown=result.markdown["markdown_texts"],
            blocks=[
                OcrBlock(label=block.label, text=block.content or "", bbox=block.bbox)
                for block in result["parsing_res_list"]
            ],
        )
        for number, result in enumerate(results, start=1)
    ]
    return OcrDocument(request_id=request_id, page_count=len(pages), pages=pages)


def _error_response(request_id: str, status_code: int, detail: str) -> JSONResponse:
    payload = OcrError(request_id=request_id, detail=detail).model_dump()
    return JSONResponse(
        content=payload,
        status_code=status_code,
        headers={"X-Request-Id": request_id},
    )


def create_ocr_app(
    pipeline: Any,
    *,
    max_upload_mb: int | None = None,
    max_pages: int | None = None,
    max_queue_size: int | None = None,
) -> FastAPI:
    upload_mb = max_upload_mb if max_upload_mb is not None else _positive_int_env("OCR_MAX_UPLOAD_MB", 50)
    page_limit = max_pages if max_pages is not None else _positive_int_env("OCR_MAX_PAGES", 20)
    queue_limit = max_queue_size if max_queue_size is not None else _positive_int_env("OCR_MAX_QUEUE_SIZE", 8)
    max_upload_bytes = upload_mb * 1024 * 1024

    runner = SerialPipelineRunner(pipeline)
    inference_lock = asyncio.Lock()
    in_flight = 0

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await runner.close()

    app = FastAPI(title="PaddleOCR 文档服务", version="1.0", lifespan=lifespan)

    cors_raw = os.environ.get("OCR_CORS_ORIGINS", "*").strip()
    cors_origins = [o.strip() for o in cors_raw.split(",") if o.strip()] if cors_raw else []
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["POST", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["X-Request-Id"],
        )

    def _get_request_id(request: Request) -> str:
        request_id = getattr(request.state, "request_id", None)
        if not request_id:
            request_id = str(uuid4())
            request.state.request_id = request_id
        return request_id

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        request_id = str(uuid4())
        request.state.request_id = request_id
        request.state.started = monotonic()
        response = await call_next(request)
        response.headers["X-Request-Id"] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        request_id = _get_request_id(request)
        elapsed = monotonic() - getattr(request.state, "started", monotonic())
        LOGGER.warning("OCR request_id=%s status=422 seconds=%.2f reason=validation_error", request_id, elapsed)
        return _error_response(request_id, 422, "请求参数无效，请使用 multipart/form-data 上传 file 字段。")

    @app.exception_handler(HTTPException)
    async def handle_http_error(request: Request, exc: HTTPException):
        request_id = _get_request_id(request)
        elapsed = monotonic() - getattr(request.state, "started", monotonic())
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        LOGGER.warning(
            "OCR request_id=%s status=%d seconds=%.2f detail=%s",
            request_id, exc.status_code, elapsed, detail,
        )
        return _error_response(request_id, exc.status_code, detail)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception):
        request_id = _get_request_id(request)
        elapsed = monotonic() - getattr(request.state, "started", monotonic())
        LOGGER.exception("OCR request_id=%s status=500 seconds=%.2f", request_id, elapsed)
        return _error_response(request_id, 500, "识别服务内部错误。")

    error_responses = {
        413: {"model": OcrError},
        422: {"model": OcrError},
        500: {"model": OcrError},
        503: {"model": OcrError},
    }

    @app.post("/v1/ocr", summary="上传图片或 PDF 并识别", responses=error_responses)
    async def recognize(request: Request, file: UploadFile) -> OcrDocument:
        nonlocal in_flight
        request_id = _get_request_id(request)
        started = getattr(request.state, "started", monotonic())

        if in_flight >= queue_limit + 1:
            await file.close()
            raise HTTPException(503, "识别队列已满，请稍后重试。")

        in_flight += 1
        try:
            async with inference_lock:
                if await request.is_disconnected():
                    LOGGER.info(
                        "OCR request_id=%s status=499 seconds=%.2f reason=client_disconnected",
                        request_id, monotonic() - started,
                    )
                    raise HTTPException(499, "客户端已断开连接。")
                try:
                    images = await run_in_threadpool(
                        read_pages,
                        file.file,
                        max_upload_bytes=max_upload_bytes,
                        max_pages=page_limit,
                    )
                finally:
                    await file.close()
                results = await runner.infer(images)
                document = await run_in_threadpool(document_result, results, request_id)
        finally:
            in_flight -= 1
            await file.close()

        LOGGER.info(
            "OCR request_id=%s status=200 pages=%d seconds=%.2f",
            request_id, document.page_count, monotonic() - started,
        )
        return document

    return app
