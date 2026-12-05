"""在 Apple Silicon 上启动 PaddleOCR-VL-1.8 文档解析服务。"""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
LOOPBACK = "127.0.0.1"
LAYOUT = ROOT / "models" / "PP-DocLayoutV4"
RECOGNIZER = ROOT / "models" / "PaddleOCR-VL-1.8"
MLX_PYTHON = ROOT / ".venv-mlx" / "bin" / "python"


def create_app():
    """由 Uvicorn 调用，两个 HTTP 入口共享同一个 PaddleX 产线。"""
    from ocr_api import register_routes
    from paddlex import create_pipeline
    from paddlex.inference.pipelines import load_pipeline_config
    from paddlex.inference.serving.basic_serving import create_pipeline_app

    config = load_pipeline_config("PaddleOCR-VL-1.8")
    modules = config["SubModules"]
    modules["LayoutDetection"]["model_dir"] = str(LAYOUT)
    modules["VLRecognition"]["genai_config"] = {
        "backend": "mlx-vlm-server",
        "server_url": os.environ["OCR_MLX_URL"],
        "client_kwargs": {"model_name": str(RECOGNIZER)},
        "max_concurrency": 1,
    }
    config["Serving"]["visualize"] = False
    pipeline = create_pipeline(config=config, device="cpu")
    app = create_pipeline_app(pipeline, config)
    mlx_url = os.environ["OCR_MLX_URL"].removesuffix("/v1")
    register_routes(app, RECOGNIZER.name, lambda: model_ready(mlx_url))
    return app


def choose_mlx_port(host, api_port):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as api, socket.socket() as mlx:
        api.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        api.bind((host, api_port))
        mlx.bind((LOOPBACK, 0))
        return mlx.getsockname()[1]


def model_ready(url):
    with build_opener(ProxyHandler({})).open(f"{url}/health", timeout=2) as response:
        status = json.load(response)
    if status.get("preload_failures"):
        raise RuntimeError(f"MLX 加载失败：{status['preload_failures']}")
    return status.get("model_ready") and status.get("loaded_model") == str(RECOGNIZER)


def wait_for_model(process, url):
    deadline = time.monotonic() + 180
    while process.poll() is None:
        if time.monotonic() >= deadline:
            raise RuntimeError("等待 MLX 加载权重超时，请检查上方的模型日志。")
        try:
            if model_ready(url):
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"MLX 服务已退出（退出码 {process.returncode}）。")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def serve(port, host=LOOPBACK):
    for path in (MLX_PYTHON, RECOGNIZER / "model.safetensors", LAYOUT / "inference.pdiparams"):
        if not path.is_file():
            raise RuntimeError(f"缺少 {path.name}，请运行 install.command 安装服务。")
    try:
        mlx_port = choose_mlx_port(host, port)
    except OSError as exc:
        raise RuntimeError(f"无法监听 {host}:{port}（{exc}）。") from exc
    mlx_url = f"http://{LOOPBACK}:{mlx_port}"
    env = os.environ.copy()
    env.update(
        OCR_MLX_URL=f"{mlx_url}/v1",
        HF_HUB_OFFLINE="1",
        HF_HOME=str(ROOT / ".cache" / "huggingface"),
        PADDLE_PDX_CACHE_HOME=str(ROOT / ".cache" / "paddlex"),
        PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True",
    )
    env["no_proxy"] = ",".join(filter(None, (env.get("no_proxy") or env.get("NO_PROXY"), LOOPBACK)))
    env["NO_PROXY"] = env["no_proxy"]
    children = []
    try:
        mlx = subprocess.Popen(
            [MLX_PYTHON, "-m", "mlx_vlm.server", "--model", RECOGNIZER, "--host", LOOPBACK, "--port", str(mlx_port),
             "--log-level", "WARNING"],
            cwd=ROOT, env=env,
        )
        children.append(mlx)
        wait_for_model(mlx, mlx_url)
        print(f"1.8 识别模型已加载，正在启动文档 API（{host}，端口 {port}）", flush=True)
        api = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "serve:create_app", "--factory",
             "--host", host, "--port", str(port)],
            cwd=ROOT, env=env,
        )
        children.append(api)
        while all(child.poll() is None for child in children):
            time.sleep(0.5)
        for name, child in zip(("MLX", "文档 API"), children):
            if child.poll() is not None:
                raise RuntimeError(f"{name} 已退出（退出码 {child.returncode}）。")
    finally:
        for child in reversed(children):
            stop(child)


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    host, port = config["host"], config["port"]
    if not isinstance(host, str) or not host.strip():
        raise ValueError("config.json 中的 host 必须是监听地址。")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("config.json 中的 port 必须是 1 至 65535 的整数。")
    return host, port


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        api_host, api_port = read_config(ROOT / "config.json")
        serve(api_port, api_host)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(str(exc))
