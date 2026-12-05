#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)/$(uname -m)" != Darwin/arm64 ]]; then
    echo "请在 Apple Silicon Mac 的原生 arm64 终端运行。" >&2
    exit 1
fi
if ! command -v uv >/dev/null; then
    echo "请先安装 uv（例如 brew install uv），再执行 ./setup.sh。" >&2
    exit 1
fi

export UV_CACHE_DIR="$PWD/.cache/uv"
export MODELSCOPE_CACHE="$PWD/.cache/modelscope"
[[ -x .venv/bin/python ]] || uv venv --python 3.11 .venv
[[ -x .venv-mlx/bin/python ]] || uv venv --python 3.12 .venv-mlx
uv pip install --python .venv/bin/python 'paddlex[ocr,serving,genai-client]==3.8.0' \
    'paddlepaddle==3.3.1' 'modelscope-hub==0.7.3'
uv pip install --python .venv-mlx/bin/python 'mlx-vlm==0.8.3' 'mlx==0.32.5' 'transformers==5.26.0'

.venv/bin/modelscope download PaddlePaddle/PP-DocLayoutV4 \
    --revision 5268ee9d77c6f938e8ae8676d357489d64ff014c \
    --local-dir models/PP-DocLayoutV4 --include 'inference.*'
.venv/bin/modelscope download PaddlePaddle/PaddleOCR-VL-1.8 \
    --revision 401692b7da8d1ee35b2c2b68f2dc87582e01a634 \
    --local-dir models/PaddleOCR-VL-1.8 --include '*.json' '*.jinja' '*.safetensors' 'tokenizer.model'
