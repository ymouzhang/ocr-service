"""/v1/ocr 接口与本地隔离启动逻辑的单元测试。"""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / ".runtime" / "home" / ".cache" / "paddlex"))
os.environ.setdefault("HOME", str(ROOT / ".runtime" / "home"))
os.environ.setdefault("TMPDIR", str(ROOT / ".runtime" / "tmp"))

from fastapi.testclient import TestClient
from PIL import Image

import ocr_api
import serve


class _FakeBlock:
    def __init__(self, label: str, content: str | None, bbox: tuple[int, int, int, int]) -> None:
        self.label = label
        self.content = content
        self.bbox = bbox


class _FakeResult(dict):
    def __init__(self, width: int, height: int, markdown_text: str, blocks: list[_FakeBlock]) -> None:
        super().__init__(width=width, height=height, parsing_res_list=blocks)
        self.markdown = {"markdown_texts": markdown_text}


class _StubPipeline:
    def __init__(self, *, delay: float = 0.0, fail: Exception | None = None, error_item: str | None = None) -> None:
        self.delay = delay
        self.fail = fail
        self.error_item = error_item
        self.thread_ids: set[int] = set()
        self.entered = threading.Event()
        self.release = threading.Event()

    def predict(self, images):
        self.thread_ids.add(threading.get_ident())
        self.entered.set()
        if self.delay > 0:
            self.release.wait(timeout=self.delay)
        if self.fail is not None:
            raise self.fail
        if self.error_item is not None:
            yield {"error": self.error_item}
            return
        for idx, image in enumerate(images, start=1):
            h, w = int(image.shape[0]), int(image.shape[1])
            yield _FakeResult(
                width=w,
                height=h,
                markdown_text=f"第 {idx} 页内容",
                blocks=[
                    _FakeBlock("text", f"第 {idx} 页内容", (1, 2, w - 1, h - 2)),
                    _FakeBlock("image", None, (0, 0, 10, 10)),
                ],
            )


def _png_bytes(width: int = 32, height: int = 24) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _pdf_bytes(num_pages: int = 2) -> bytes:
    pages = [Image.new("RGB", (40, 30), color=(255, 255, 255)) for _ in range(num_pages)]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:])
    return buf.getvalue()


class OcrApiTest(unittest.TestCase):
    def test_only_v1_ocr_route_is_exposed(self) -> None:
        app = ocr_api.create_ocr_app(_StubPipeline())
        user_routes = {
            (method, route.path)
            for route in app.routes
            if hasattr(route, "methods") and not route.path.startswith(("/openapi", "/docs", "/redoc"))
            for method in route.methods
        }
        self.assertEqual(user_routes, {("POST", "/v1/ocr")})

        with TestClient(app) as client:
            for method, path in (
                ("GET", "/health"),
                ("GET", "/readyz"),
                ("POST", "/ocr"),
                ("POST", "/layout-parsing"),
                ("POST", "/restructure-pages"),
            ):
                resp = client.request(method, path)
                self.assertEqual(resp.status_code, 404, f"{method} {path} should not exist")

    def test_recognize_image_and_pdf_success(self) -> None:
        pipeline = _StubPipeline()
        app = ocr_api.create_ocr_app(pipeline)
        with TestClient(app) as client:
            resp = client.post("/v1/ocr", files={"file": ("sample.png", _png_bytes(64, 48), "image/png")})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(resp.headers["X-Request-Id"], body["request_id"])
            self.assertEqual(body["page_count"], 1)
            self.assertEqual(body["pages"][0]["number"], 1)
            self.assertEqual(body["pages"][0]["width"], 64)
            self.assertEqual(body["pages"][0]["height"], 48)
            self.assertEqual(body["pages"][0]["blocks"][1]["text"], "")

            pdf_resp = client.post("/v1/ocr", files={"file": ("doc.pdf", _pdf_bytes(2), "application/pdf")})
            self.assertEqual(pdf_resp.status_code, 200)
            pdf_body = pdf_resp.json()
            self.assertEqual(pdf_body["page_count"], 2)
            self.assertEqual([p["number"] for p in pdf_body["pages"]], [1, 2])
            # 确认两次推理落在同一个固定工作线程上。
            self.assertEqual(len(pipeline.thread_ids), 1)

    def test_cors_allows_local_html_test_page(self) -> None:
        app = ocr_api.create_ocr_app(_StubPipeline())
        with TestClient(app) as client:
            resp = client.post(
                "/v1/ocr",
                headers={"Origin": "null"},
                files={"file": ("sample.png", _png_bytes(), "image/png")},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("access-control-allow-origin"), "*")
            self.assertIn("X-Request-Id", resp.headers.get("access-control-expose-headers", ""))

    def test_validation_and_error_responses(self) -> None:
        app = ocr_api.create_ocr_app(_StubPipeline(), max_upload_mb=1, max_pages=2)
        with TestClient(app) as client:
            # 缺少 file 字段
            missing = client.post("/v1/ocr")
            self.assertEqual(missing.status_code, 422)
            self.assertEqual(missing.headers["X-Request-Id"], missing.json()["request_id"])

            # 空文件
            empty = client.post("/v1/ocr", files={"file": ("empty.png", b"", "image/png")})
            self.assertEqual(empty.status_code, 422)
            self.assertEqual(empty.headers["X-Request-Id"], empty.json()["request_id"])

            # 无法解码的内容
            corrupt = client.post("/v1/ocr", files={"file": ("bad.bin", b"not-an-image", "application/octet-stream")})
            self.assertEqual(corrupt.status_code, 422)
            self.assertEqual(corrupt.headers["X-Request-Id"], corrupt.json()["request_id"])

            # 超过体积上限（1 MB）
            too_big = client.post("/v1/ocr", files={"file": ("big.bin", b"x" * (1024 * 1024 + 1), "application/octet-stream")})
            self.assertEqual(too_big.status_code, 413)
            self.assertEqual(too_big.headers["X-Request-Id"], too_big.json()["request_id"])

            # 超过页数上限（2 页）
            too_many_pages = client.post("/v1/ocr", files={"file": ("three.pdf", _pdf_bytes(3), "application/pdf")})
            self.assertEqual(too_many_pages.status_code, 422)
            self.assertIn("超过上限", too_many_pages.json()["detail"])

    def test_internal_error_returns_unified_json_with_request_id(self) -> None:
        app = ocr_api.create_ocr_app(_StubPipeline(fail=RuntimeError("boom")))
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/v1/ocr", files={"file": ("sample.png", _png_bytes(), "image/png")})
            self.assertEqual(resp.status_code, 500)
            body = resp.json()
            self.assertEqual(resp.headers["X-Request-Id"], body["request_id"])
            self.assertEqual(body["detail"], "识别服务内部错误。")

    def test_queue_backpressure_returns_503(self) -> None:
        pipeline = _StubPipeline(delay=5.0)
        app = ocr_api.create_ocr_app(pipeline, max_queue_size=0)
        first_result: dict[str, int] = {}

        with TestClient(app) as client:
            def _send_first() -> None:
                resp = client.post("/v1/ocr", files={"file": ("a.png", _png_bytes(), "image/png")})
                first_result["status"] = resp.status_code

            worker = threading.Thread(target=_send_first)
            worker.start()
            self.assertTrue(pipeline.entered.wait(timeout=3.0))
            try:
                second = client.post("/v1/ocr", files={"file": ("b.png", _png_bytes(), "image/png")})
                self.assertEqual(second.status_code, 503)
                self.assertEqual(second.headers["X-Request-Id"], second.json()["request_id"])
            finally:
                pipeline.release.set()
                worker.join(timeout=5.0)

        self.assertEqual(first_result.get("status"), 200)


class ServeIsolationTest(unittest.TestCase):
    def test_isolated_env_points_inside_runtime(self) -> None:
        env = serve.isolated_env(mlx_url="http://127.0.0.1:9999/v1")
        runtime_str = str(serve.RUNTIME)
        for key in ("HOME", "XDG_CACHE_HOME", "HF_HOME", "PADDLE_PDX_CACHE_HOME", "MODELSCOPE_CACHE", "TMPDIR"):
            self.assertTrue(env[key].startswith(runtime_str), f"{key}={env[key]} should stay inside .runtime")
        self.assertEqual(env["OCR_MLX_URL"], "http://127.0.0.1:9999/v1")
        self.assertIn("127.0.0.1", env["no_proxy"])

    def test_verify_models_detects_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                serve.verify_models(Path(tmp))

    def test_verify_models_passes_on_workspace_models(self) -> None:
        serve.verify_models(serve.MODELS)


if __name__ == "__main__":
    unittest.main()
