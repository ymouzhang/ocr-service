"""在 Apple Silicon 上以项目隔离方式启动 MLX + PaddleOCR-VL 服务。"""

from __future__ import annotations

import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
MODELS = ROOT / "models"
LAYOUT_NAME = "PP-DocLayoutV4"
RECOGNIZER_NAME = "PaddleOCR-VL-1.8"
LAYOUT_DIR = MODELS / LAYOUT_NAME
RECOGNIZER_DIR = MODELS / RECOGNIZER_NAME
MLX_PYTHON = ROOT / ".venv-mlx" / "bin" / "python"
LOOPBACK = "127.0.0.1"

MODEL_SPECS: dict[str, dict[str, int]] = {
    LAYOUT_NAME: {
        "inference.yml": 1482,
        "inference.json": 1277796,
        "inference.pdiparams": 135557882,
    },
    RECOGNIZER_NAME: {
        "inference.yml": 43,
        "args.json": 32540,
        "config.json": 2059,
        "configuration.json": 29,
        "generation_config.json": 133,
        "preprocessor_config.json": 641,
        "processor_config.json": 137,
        "chat_template.jinja": 1474,
        "special_tokens_map.json": 1152,
        "added_tokens.json": 25435,
        "tokenizer.model": 1614363,
        "tokenizer.json": 11189060,
        "tokenizer_config.json": 186948,
        "model.safetensors": 1917255968,
    },
}

LOGGER = logging.getLogger("ocr_service")


def configure_logging() -> logging.Logger:
    """配置带时间戳的控制台与轮转文件日志，全部写入项目内 .runtime/logs。"""
    if LOGGER.handlers:
        return LOGGER
    log_dir = RUNTIME / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    file_handler = RotatingFileHandler(
        log_dir / "service.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(stream_handler)
    LOGGER.propagate = False
    return LOGGER


def isolated_env(mlx_url: str | None = None) -> dict[str, str]:
    """将 HOME、缓存和临时目录全部隔离到项目 .runtime 下，避免污染 macOS 环境。"""
    home = RUNTIME / "home"
    cache = home / ".cache"
    tmp = RUNTIME / "tmp"
    for directory in (
        cache / "huggingface",
        cache / "paddlex",
        cache / "modelscope",
        home / ".config",
        home / ".local" / "share",
        home / "Library" / "Caches",
        tmp,
        RUNTIME / "logs",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        HOME=str(home),
        XDG_CACHE_HOME=str(cache),
        XDG_CONFIG_HOME=str(home / ".config"),
        XDG_DATA_HOME=str(home / ".local" / "share"),
        HF_HOME=str(cache / "huggingface"),
        PADDLE_PDX_CACHE_HOME=str(cache / "paddlex"),
        MODELSCOPE_CACHE=str(cache / "modelscope"),
        TMPDIR=str(tmp),
        HF_HUB_OFFLINE="1",
        PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
    )
    if mlx_url is not None:
        env["OCR_MLX_URL"] = mlx_url

    existing_no_proxy = env.get("no_proxy") or env.get("NO_PROXY") or ""
    entries = [item.strip() for item in existing_no_proxy.split(",") if item.strip()]
    for host in (LOOPBACK, "localhost"):
        if host not in entries:
            entries.append(host)
    no_proxy_value = ",".join(entries)
    env["no_proxy"] = no_proxy_value
    env["NO_PROXY"] = no_proxy_value
    return env


def verify_models(models_root: Path = MODELS) -> None:
    """校验本地模型文件是否完整，避免运行阶段隐式联网下载。"""
    missing: list[str] = []
    for name, files in MODEL_SPECS.items():
        directory = models_root / name
        for filename, expected_size in files.items():
            path = directory / filename
            if not path.is_file() or path.stat().st_size != expected_size:
                missing.append(f"{name}/{filename}")
    if missing:
        preview = ", ".join(missing[:3])
        suffix = f" 等 {len(missing)} 个文件" if len(missing) > 3 else ""
        raise RuntimeError(f"模型文件缺失或不完整（{preview}{suffix}），请先运行 ./setup.sh。")


def create_app():
    """由 Uvicorn 调用，仅构建对外暴露 /v1/ocr 的 FastAPI 应用。"""
    configure_logging()
    from ocr_api import create_ocr_app
    from paddlex import create_pipeline
    from paddlex.inference.pipelines import load_pipeline_config

    config = load_pipeline_config(RECOGNIZER_NAME)
    config["use_doc_postprocess"] = False
    modules = config["SubModules"]
    modules["LayoutDetection"]["model_dir"] = str(LAYOUT_DIR)
    modules["VLRecognition"]["genai_config"] = {
        "backend": "mlx-vlm-server",
        "server_url": os.environ["OCR_MLX_URL"],
        "client_kwargs": {"model_name": str(RECOGNIZER_DIR)},
        "max_concurrency": 1,
    }
    pipeline = create_pipeline(config=config, device="cpu")
    return create_ocr_app(pipeline)


def choose_mlx_port(host: str, api_port: int) -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as api, socket.socket(socket.AF_INET) as mlx:
        api.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        api.bind((host, api_port))
        mlx.bind((LOOPBACK, 0))
        return mlx.getsockname()[1]


def model_ready(url: str) -> bool:
    with build_opener(ProxyHandler({})).open(f"{url}/health", timeout=2) as response:
        status = json.load(response)
    if status.get("preload_failures"):
        raise RuntimeError(f"MLX 加载失败：{status['preload_failures']}")
    return bool(status.get("model_ready") and status.get("loaded_model") == str(RECOGNIZER_DIR))


def wait_for_model(process: subprocess.Popen, url: str, timeout_seconds: int = 180) -> None:
    deadline = time.monotonic() + timeout_seconds
    while process.poll() is None:
        if time.monotonic() >= deadline:
            raise RuntimeError("等待 MLX 加载权重超时，请检查上方日志。")
        try:
            if model_ready(url):
                return
        except (URLError, TimeoutError, OSError, ValueError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"MLX 服务已退出（退出码 {process.returncode}）。")


def stop_process(process: subprocess.Popen, *, sig: int = signal.SIGTERM, timeout: int = 30) -> None:
    if process.poll() is not None:
        return
    process.send_signal(sig)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def serve(host: str, port: int) -> None:
    configure_logging()
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise RuntimeError("此服务需要 Apple Silicon Mac（Darwin/arm64）。")
    if not MLX_PYTHON.is_file():
        raise RuntimeError("缺少项目内 .venv-mlx 环境，请先运行 ./setup.sh。")
    verify_models()

    try:
        mlx_port = choose_mlx_port(host, port)
    except OSError as exc:
        raise RuntimeError(f"无法监听 {host}:{port}（{exc}）。") from exc

    mlx_url = f"http://{LOOPBACK}:{mlx_port}"
    env = isolated_env(mlx_url=f"{mlx_url}/v1")

    mlx: subprocess.Popen | None = None
    api: subprocess.Popen | None = None
    try:
        LOGGER.info("正在启动 MLX 识别服务（%s）...", mlx_url)
        mlx = subprocess.Popen(
            [
                str(MLX_PYTHON),
                "-m",
                "mlx_vlm.server",
                "--model",
                str(RECOGNIZER_DIR),
                "--host",
                LOOPBACK,
                "--port",
                str(mlx_port),
                "--log-level",
                "WARNING",
            ],
            cwd=ROOT,
            env=env,
        )
        wait_for_model(mlx, mlx_url)
        LOGGER.info("MLX 权重已就绪，正在启动 POST /v1/ocr 服务（http://%s:%d）...", host, port)

        api = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "serve:create_app",
                "--factory",
                "--host",
                host,
                "--port",
                str(port),
                "--no-access-log",
            ],
            cwd=ROOT,
            env=env,
        )
        while mlx.poll() is None and api.poll() is None:
            time.sleep(0.5)
        if mlx.poll() is not None:
            raise RuntimeError(f"MLX 服务已退出（退出码 {mlx.returncode}）。")
        if api.poll() is not None:
            raise RuntimeError(f"文档 API 服务已退出（退出码 {api.returncode}）。")
    finally:
        # 先向 Uvicorn 发送 SIGINT 以走完在途请求的优雅退出，避开 Paddle 对 SIGTERM 的硬中止。
        if api is not None:
            stop_process(api, sig=signal.SIGINT, timeout=30)
        if mlx is not None:
            stop_process(mlx, sig=signal.SIGTERM, timeout=15)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动本地隔离的 MLX OCR 服务（仅暴露 POST /v1/ocr）")
    parser.add_argument(
        "--host",
        default=os.environ.get("OCR_HOST", LOOPBACK),
        help="监听地址（默认 127.0.0.1，可通过 OCR_HOST 配置）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("OCR_PORT", "8866")),
        help="监听端口（默认 8866，可通过 OCR_PORT 配置）",
    )
    args = parser.parse_args(argv)
    if not isinstance(args.host, str) or not args.host.strip():
        parser.error("--host 不能为空。")
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须在 1 至 65535 之间。")
    return args


def main(argv: list[str] | None = None) -> None:
    def _interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _interrupt)
    try:
        args = parse_args(argv)
        serve(args.host, args.port)
    except KeyboardInterrupt:
        LOGGER.info("收到停止信号，服务已退出。")
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
