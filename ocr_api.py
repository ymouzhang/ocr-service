"""供业务模块调用的 OCR HTTP 接口。"""

import asyncio
import logging
from time import monotonic
from uuid import uuid4

from fastapi import FastAPI, HTTPException, UploadFile
from paddlex.inference.serving.infra.models import AIStudioNoResultResponse
from paddlex.inference.serving.infra.utils import ImageTooLargeError, file_to_images
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool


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


def read_pages(upload):
    data = upload.read()
    if not data:
        raise HTTPException(422, "上传的文件为空。")
    kind = "PDF" if b"%PDF-" in data[:1024] else "IMAGE"
    try:
        images, _ = file_to_images(data, kind)
    except ImageTooLargeError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(422, "无法解码文件，请上传可读取的图片或 PDF。") from exc
    if not images:
        raise HTTPException(422, "文件没有可识别的页面。")
    return images


def document_result(results, request_id):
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


def register_routes(app: FastAPI, model_name, model_ready):
    app.title = "PaddleOCR 文档服务"
    app.version = "1.0"
    # 等待中的上传保持在临时文件中，每次只展开一份文档的页面。
    inference_lock = asyncio.Lock()
    error_model = {"model": AIStudioNoResultResponse}

    @app.get("/readyz", summary="检查文档 API 和识别模型", responses={503: error_model})
    def readiness():
        try:
            ready = model_ready()
        except (OSError, RuntimeError, ValueError):
            ready = False
        if not ready:
            raise HTTPException(503, "识别模型尚未就绪。")
        return {"status": "ready", "model": model_name}

    @app.post("/ocr", include_in_schema=False)
    @app.post("/v1/ocr", summary="上传图片或 PDF 并识别", responses={422: error_model, 500: error_model})
    async def recognize(file: UploadFile) -> OcrDocument:
        request_id = str(uuid4())
        started = monotonic()
        async with inference_lock:
            images = await run_in_threadpool(read_pages, file.file)
            results = await app.state.context.pipeline.infer(images)
            document = await run_in_threadpool(document_result, results, request_id)
        logging.getLogger("uvicorn.error").info(
            "OCR request_id=%s pages=%d seconds=%.2f", request_id, document.page_count, monotonic() - started
        )
        return document
