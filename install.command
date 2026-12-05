#!/usr/bin/env python3
"""安装或更新当前用户的 macOS OCR 后台服务。"""

import fcntl
import json
import os
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

from serve import choose_mlx_port, read_config

PROJECT = Path(__file__).resolve().parent
LIBRARY = Path.home() / "Library"
RUNTIME = LIBRARY / "Application Support" / "ocr-service"
LOG = LIBRARY / "Logs" / "ocr-service" / "service.log"
LABEL = "local.ocr-service"
PLIST = LIBRARY / "LaunchAgents" / f"{LABEL}.plist"
DOMAIN = f"gui/{os.getuid()}"
TARGET = f"{DOMAIN}/{LABEL}"


def prepare_runtime(uv):
    env = dict(os.environ, UV_CACHE_DIR=str(PROJECT / ".cache/uv"),
               MODELSCOPE_CACHE=str(RUNTIME / ".cache/modelscope"))
    environments = [
        (".venv", "3.11", ["paddlex[ocr,serving,genai-client]==3.8.0", "paddlepaddle==3.3.1",
                           "modelscope-hub==0.7.3", "python-multipart==0.0.34"]),
        (".venv-mlx", "3.12", ["mlx-vlm==0.8.3", "mlx==0.32.5", "transformers==5.26.0"]),
    ]
    for directory, version, packages in environments:
        venv = RUNTIME / directory
        python = venv / "bin/python"
        if not python.is_file():
            subprocess.run([uv, "venv", "--python", version, venv], check=True, env=env)
        subprocess.run([uv, "pip", "install", "--python", python, *packages], check=True, env=env)

    snapshots = [
        ("PP-DocLayoutV4", "5268ee9d77c6f938e8ae8676d357489d64ff014c", ["inference.*"]),
        ("PaddleOCR-VL-1.8", "401692b7da8d1ee35b2c2b68f2dc87582e01a634",
         ["*.json", "*.jinja", "*.safetensors", "tokenizer.model"]),
    ]
    for name, revision, patterns in snapshots:
        target = RUNTIME / "models" / name
        target.mkdir(parents=True, exist_ok=True)
        for pattern in patterns:
            for source in (PROJECT / "models" / name).glob(pattern):
                destination = target / source.name
                if source.is_file() and not destination.exists():
                    shutil.copy2(source, destination)
        subprocess.run(
            [RUNTIME / ".venv/bin/modelscope", "download", f"PaddlePaddle/{name}",
             "--revision", revision, "--local-dir", target, "--include", *patterns],
            check=True, env=env,
        )


def loaded():
    return subprocess.run(["/bin/launchctl", "print", TARGET], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def unload():
    subprocess.run(["/bin/launchctl", "bootout", TARGET], check=True)
    deadline = time.monotonic() + 45
    while loaded():
        if time.monotonic() >= deadline:
            raise RuntimeError("等待上一版本退出超时。")
        time.sleep(0.25)


def write_atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def wait_until_ready(host, port):
    address = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    if ":" in address:
        address = f"[{address}]"
    url = f"http://{address}:{port}"
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        try:
            with opener.open(url + "/readyz", timeout=3) as response:
                status = json.load(response)
            if status == {"status": "ready", "model": "PaddleOCR-VL-1.8"}:
                return url
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"服务未就绪。日志位于 {LOG}")


def activate(host, port):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    job = {
        "Label": LABEL,
        "ProgramArguments": [str(RUNTIME / ".venv/bin/python"), "-u", str(RUNTIME / "serve.py")],
        "WorkingDirectory": str(RUNTIME),
        "RunAtLoad": True, "KeepAlive": True, "ThrottleInterval": 5, "ExitTimeOut": 30,
        "StandardOutPath": str(LOG), "StandardErrorPath": str(LOG),
    }
    files = {RUNTIME / name: (PROJECT / name).read_bytes()
             for name in ("serve.py", "ocr_api.py", "config.json")}
    files[PLIST] = plistlib.dumps(job)
    previous = {path: path.read_bytes() if path.exists() else None for path in files}
    was_loaded = loaded()
    if was_loaded:
        unload()
    try:
        choose_mlx_port(host, port)
        for path, data in files.items():
            write_atomic(path, data)
        subprocess.run(["/bin/launchctl", "enable", TARGET], check=True)
        subprocess.run(["/bin/launchctl", "bootstrap", DOMAIN, PLIST], check=True)
        return wait_until_ready(host, port)
    except (Exception, KeyboardInterrupt):
        if loaded():
            unload()
        for path, data in previous.items():
            if data is None:
                path.unlink(missing_ok=True)
            else:
                write_atomic(path, data)
        if was_loaded:
            subprocess.run(["/bin/launchctl", "bootstrap", DOMAIN, PLIST], check=True)
        raise


def install():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise RuntimeError("此服务需要 Apple Silicon Mac。")
    uv = shutil.which("uv")
    if not uv:
        uv = next((p for p in (Path.home() / ".local/bin/uv", Path("/opt/homebrew/bin/uv"))
                   if os.access(p, os.X_OK)), None)
    if not uv:
        raise RuntimeError("请先安装 uv，再打开此安装程序。")
    host, port = read_config(PROJECT / "config.json")
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare_runtime(uv)
        url = activate(host, port)
    print(f"OCR HTTP 服务已就绪 {url}/docs", flush=True)


if __name__ == "__main__":
    try:
        install()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"安装失败：{exc}")
