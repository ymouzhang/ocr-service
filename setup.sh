#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)/$(uname -m)" != "Darwin/arm64" ]]; then
    echo "请在 Apple Silicon Mac（Darwin/arm64）上执行 ./setup.sh。" >&2
    exit 1
fi

UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" ]]; then
    for candidate in "$HOME/.local/bin/uv" "/opt/homebrew/bin/uv" "/usr/local/bin/uv"; do
        if [[ -x "$candidate" ]]; then
            UV_BIN="$candidate"
            break
        fi
    done
fi
if [[ -z "$UV_BIN" ]]; then
    echo "未找到 uv，请先安装 uv（例如 brew install uv），再执行 ./setup.sh。" >&2
    exit 1
fi

RUNTIME_DIR="$PWD/.runtime"
mkdir -p \
    "$RUNTIME_DIR/home/.cache/huggingface" \
    "$RUNTIME_DIR/home/.cache/paddlex" \
    "$RUNTIME_DIR/home/.cache/modelscope" \
    "$RUNTIME_DIR/home/.config" \
    "$RUNTIME_DIR/home/.local/share" \
    "$RUNTIME_DIR/home/Library/Caches" \
    "$RUNTIME_DIR/python" \
    "$RUNTIME_DIR/cache/uv" \
    "$RUNTIME_DIR/tmp" \
    "$RUNTIME_DIR/logs"

# 将所有缓存、独立 Python 与模型下载器隔离在项目 .runtime 目录内，不污染 macOS 环境。
export HOME="$RUNTIME_DIR/home"
export XDG_CACHE_HOME="$RUNTIME_DIR/home/.cache"
export XDG_CONFIG_HOME="$RUNTIME_DIR/home/.config"
export XDG_DATA_HOME="$RUNTIME_DIR/home/.local/share"
export UV_CACHE_DIR="$RUNTIME_DIR/cache/uv"
export UV_PYTHON_INSTALL_DIR="$RUNTIME_DIR/python"
export UV_PYTHON_PREFERENCE="only-managed"
export MODELSCOPE_CACHE="$RUNTIME_DIR/home/.cache/modelscope"
export PADDLE_PDX_CACHE_HOME="$RUNTIME_DIR/home/.cache/paddlex"
export HF_HOME="$RUNTIME_DIR/home/.cache/huggingface"
export TMPDIR="$RUNTIME_DIR/tmp"
export PYTHONDONTWRITEBYTECODE="1"

[[ -x .venv/bin/python ]] || "$UV_BIN" venv --python 3.11 .venv
[[ -x .venv-mlx/bin/python ]] || "$UV_BIN" venv --python 3.12 .venv-mlx

"$UV_BIN" pip install --python .venv/bin/python \
    'paddlex[ocr,serving,genai-client]==3.8.0' \
    'paddlepaddle==3.3.1' \
    'modelscope-hub==0.7.3' \
    'python-multipart==0.0.34'

"$UV_BIN" pip install --python .venv-mlx/bin/python \
    'mlx-vlm==0.8.3' \
    'mlx==0.32.5' \
    'transformers==5.26.0'

if ! .venv/bin/python -c "import serve; serve.verify_models()" >/dev/null 2>&1; then
    .venv/bin/modelscope download PaddlePaddle/PP-DocLayoutV4 \
        --revision 5268ee9d77c6f938e8ae8676d357489d64ff014c \
        --local-dir models/PP-DocLayoutV4 --include 'inference.*'
    .venv/bin/modelscope download PaddlePaddle/PaddleOCR-VL-1.8 \
        --revision 401692b7da8d1ee35b2c2b68f2dc87582e01a634 \
        --local-dir models/PaddleOCR-VL-1.8 --include '*.json' '*.jinja' '*.safetensors' 'tokenizer.model'
    .venv/bin/python -c "import serve; serve.verify_models()"
fi

echo "环境与模型已就绪。启动服务：.venv/bin/python serve.py"
