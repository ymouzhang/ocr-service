"""在 Apple Silicon 上启动 PaddleOCR-VL-1.8 文档解析服务。"""

import argparse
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
MLX_SERVER = ROOT / ".venv-mlx" / "bin" / "mlx_vlm.server"


def create_app():
    """由 Uvicorn 调用，保留 PaddleX 的文档 API 和 v1.8 默认版面规则。"""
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
    return create_pipeline_app(pipeline, config)


def choose_mlx_port(api_port):
    with socket.socket() as api, socket.socket() as mlx:
        api.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        api.bind((LOOPBACK, api_port))
        mlx.bind((LOOPBACK, 0))
        return mlx.getsockname()[1]


def wait_for_model(process, url):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 180
    while process.poll() is None:
        if time.monotonic() >= deadline:
            raise RuntimeError("等待 MLX 加载权重超时，请检查上方的模型日志。")
        try:
            with opener.open(f"{url}/health", timeout=2) as response:
                status = json.load(response)
        except (URLError, TimeoutError):
            time.sleep(0.5)
            continue
        if status.get("preload_failures"):
            raise RuntimeError(f"MLX 加载失败：{status['preload_failures']}")
        if status.get("model_ready") and status.get("loaded_model") == str(RECOGNIZER):
            return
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


def serve(port):
    for path in (MLX_SERVER, RECOGNIZER / "model.safetensors", LAYOUT / "inference.pdiparams"):
        if not path.is_file():
            raise RuntimeError(f"缺少 {path.name}，请先运行 ./setup.sh。")
    try:
        mlx_port = choose_mlx_port(port)
    except OSError as exc:
        raise RuntimeError(f"无法监听 {LOOPBACK}:{port}，可用 --port 指定其他端口。") from exc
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
            [MLX_SERVER, "--model", RECOGNIZER, "--host", LOOPBACK, "--port", str(mlx_port),
             "--log-level", "WARNING"],
            cwd=ROOT, env=env, start_new_session=True,
        )
        children.append(mlx)
        wait_for_model(mlx, mlx_url)
        print(f"1.8 识别模型已加载，正在启动文档 API http://{LOOPBACK}:{port}", flush=True)
        api = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "serve:create_app", "--factory",
             "--host", LOOPBACK, "--port", str(port)],
            cwd=ROOT, env=env, start_new_session=True,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8866, help="本机文档 API 端口（默认 8866）")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须在 1 到 65535 之间")

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        serve(args.port)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
