# ocr-service

基于 Apple Silicon MLX 的本地文档识别服务（PP-DocLayoutV4 + [PaddleOCR-VL-1.8](https://modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8)），仅对外暴露 `POST /v1/ocr`。环境、模型、缓存与日志全部隔离在项目目录内，不污染 macOS，删除目录即可彻底清理。

## 快速开始

环境要求：Apple Silicon Mac（`Darwin/arm64`）、已安装 `uv`（`brew install uv`）。

```sh
./setup.sh                 # 首次安装独立 Python、虚拟环境与模型（约 2.1 GB）
.venv/bin/python serve.py  # 启动服务，默认监听 http://127.0.0.1:8866
```

- 自定义地址/端口：`.venv/bin/python serve.py --host 0.0.0.0 --port 8866`
- 停止服务：`Ctrl+C` 或 `SIGTERM`（自动优雅退出 API 与 MLX 进程）
- 运行日志：`.runtime/logs/service.log`（自动轮转）

## 接口说明

**`POST /v1/ocr`** — `multipart/form-data`，必填字段 `file`（图片或 PDF）。交互文档：`http://127.0.0.1:8866/docs`。

```sh
curl -X POST http://127.0.0.1:8866/v1/ocr -F "file=@sample.pdf"
```

成功响应：

```json
{
  "request_id": "45054a33-7abd-4c35-bcd0-244b7cafde48",
  "page_count": 1,
  "pages": [
    {
      "number": 1,
      "width": 1040,
      "height": 640,
      "markdown": "收据编号 20261205",
      "blocks": [
        {"label": "text", "text": "收据编号 20261205", "bbox": [71, 212, 424, 257]}
      ]
    }
  ]
}
```

- `number` 从 1 开始；`bbox` 为 `[左, 上, 右, 下]` 像素坐标。
- 响应头均带 `X-Request-Id`，异常统一返回 `{"request_id": "...", "detail": "..."}`。
- 状态码：`413` 文件超限、`422` 文件为空/无法解码/页数超限、`503` 队列已满、`500` 内部错误。

## 配置项

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OCR_HOST` / `OCR_PORT` | `127.0.0.1` / `8866` | 监听地址与端口（命令行参数优先） |
| `OCR_MAX_UPLOAD_MB` | `50` | 单文件体积上限（MB） |
| `OCR_MAX_PAGES` | `20` | 单文档页数上限 |
| `OCR_MAX_QUEUE_SIZE` | `8` | 最大排队请求数 |

## 测试

```sh
.venv/bin/python -m unittest discover -s tests -v
```
