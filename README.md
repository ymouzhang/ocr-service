# ocr-service

在 Apple Silicon Mac 上解析图片和多页 PDF。PP-DocLayoutV4 在 CPU 上划分版面并确定阅读顺序，MLX 在 Apple GPU 上运行 ModelScope 发布的 PaddleOCR-VL-1.8 原始识别权重。服务返回逐页 Markdown 和包含区域类别、坐标、内容的 JSON。[ModelScope 模型卡](https://modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8) · [官方 Apple Silicon 指南](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/PaddleOCR-VL-Apple-Silicon.html)

## 安装与启动

在项目目录执行以下命令。首次安装需要联网和 `uv`（可通过 `brew install uv` 安装）。脚本创建两个项目专用的 Python 环境，从 ModelScope 下载约 2.1 GB 的模型文件到 `models/`。再次运行安装脚本可复用已下载的文件。

```bash
./setup.sh
.venv/bin/python serve.py
```

安装完成后，日常启动只需第二条命令。服务在模型加载后监听 `127.0.0.1:8866`，文档内容在本机处理。按 Ctrl+C 可同时停止文档 API 和 MLX 推理进程。端口已占用时，启动命令和下方的客户端命令都支持 `--port 8877`。

## 识别文件

在另一个终端进入项目目录，把示例路径替换成自己的文件。默认输出 Markdown，`--json` 输出包含所有页面和版面区域的完整响应。

```bash
python3 ocr.py "/路径/图片.png"
python3 ocr.py "/路径/文档.pdf" > result.md
python3 ocr.py "/路径/文档.pdf" --json > result.json
```

Markdown 中的插图引用可与完整 JSON 里逐页的 `markdown.images` 对应。

## HTTP API

使用 `GET /health` 查询状态。交互式接口文档位于 [本机 API 文档](http://127.0.0.1:8866/docs)。

```bash
curl -fsS http://127.0.0.1:8866/health
```

向 `POST /layout-parsing` 提交 JSON。`file` 是文件的 Base64 编码，`fileType` 取 `1` 表示图片、取 `0` 表示 PDF。下面的示例使用项目环境中的 `requests`。

```python
import base64
from pathlib import Path

import requests

data = Path("文档.pdf").read_bytes()
response = requests.post(
    "http://127.0.0.1:8866/layout-parsing",
    json={
        "file": base64.b64encode(data).decode("ascii"),
        "fileType": 0,
        "visualize": False,
        "returnMarkdownImages": False,
    },
    timeout=1800,
)
response.raise_for_status()
for page in response.json()["result"]["layoutParsingResults"]:
    print(page["markdown"]["text"])
```

版面区域位于每页的 `prunedResult.parsing_res_list`。图表和印章默认保留为图像。需要识别其内容时，分别在请求中加入 `"useChartRecognition": true` 或 `"useSealRecognition": true`。[PaddleOCR-VL 1.8 使用说明](https://www.paddleocr.ai/latest/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.html)

当前 MLX 后端使用模型预处理器自带的图像像素范围。PaddleX 的请求参数 `minPixels`、`maxPixels` 在该后端不生效。
