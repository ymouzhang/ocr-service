# ocr-service

供其他模块调用的文档识别 HTTP 服务。在 Apple Silicon Mac 上使用 Docker Compose 运行，容器内由 CPU 执行 PP-DocLayoutV4 版面分析和 PaddleOCR-VL-1.8 文字识别。上传图片或多页 PDF 即可取得每页的 Markdown、文字块及坐标。[ModelScope 模型卡](https://modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8)

## Docker Compose 部署

启动 Docker Desktop，在项目目录执行

```sh
BUILDX_CONFIG="$PWD/.runtime/docker/buildx" docker compose up -d --build --wait
```

Compose 等待两个模型加载完成并通过健康检查。镜像包含 Python、用于版面分析的 Paddle 和用于文字识别的 Transformers。服务优先复用 `models/` 中的权重，缺少文件时从 ModelScope 的固定版本下载，两套完整权重合计约 2.1 GB。首次构建和下载需要联网。[PaddleOCR-VL-1.8 推理文档](https://www.paddleocr.ai/main/en/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.html)

宿主机上的调用方使用 `http://127.0.0.1:8866`，同一 Compose 网络里的模块使用 `http://ocr:8866`。其他 Compose 项目可通过外部网络接入本项目的默认网络 `ocr-service_default`。默认端口仅发布到本机。需要跨主机调用时，设置 `OCR_BIND_ADDRESS` 为 Mac 的局域网地址，按需设置 `OCR_PORT`，然后再次执行部署命令。

| 项目内路径 | 内容 |
| --- | --- |
| `models/` | 版面和识别模型，重新构建镜像时可复用 |
| `.runtime/home/` | 推理框架和模型下载器的缓存 |
| `.runtime/tmp/` | 上传文件和推理过程使用的临时文件 |
| `.runtime/logs/service.log` | 启动、异常和请求日志 |
| `.runtime/docker/buildx/` | Docker 构建客户端的状态记录 |

容器根文件系统只读，应用写入通过上述目录绑定到项目内。Docker Desktop 自身管理的镜像层和容器记录位于它的磁盘镜像中。[Docker Desktop 的 macOS 存储说明](https://docs.docker.com/desktop/troubleshoot-and-support/faqs/macfaqs/#where-does-docker-desktop-store-linux-containers-and-images)

用 `docker compose ps` 查看就绪状态，使用 `docker compose down` 停止并移除服务容器。再次启动时会复用项目中的模型。

## HTTP 接口

默认地址为 `http://127.0.0.1:8866`。在交互文档中打开 `POST /v1/ocr`，选择 **Try it out** 即可上传文件。其他模块可使用 OpenAPI 描述生成客户端。[交互式文档](http://127.0.0.1:8866/docs) · [OpenAPI 描述](http://127.0.0.1:8866/openapi.json)

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/v1/ocr` | 提交 `multipart/form-data`，必填字段 `file` 为图片或 PDF 的二进制内容 |
| GET | `/readyz` | 模型就绪后返回 `{"status":"ready","model":"PaddleOCR-VL-1.8"}` |

以下函数可直接在使用 `requests` 的 Python 业务模块中调用。其他语言使用相同的表单字段即可。

```python
import requests


def recognize_document(path, base_url="http://127.0.0.1:8866"):
    with open(path, "rb") as document:
        response = requests.post(
            f"{base_url}/v1/ocr",
            files={"file": document},
            timeout=(5, 1800),
        )
    response.raise_for_status()
    return response.json()
```

成功响应示例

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

`number` 从 1 开始。`width`、`height` 是识别时的页面像素尺寸，PDF 使用渲染后的页面尺寸。`bbox` 依次是左、上、右、下边界，以页面左上角为原点。`request_id` 可用于在服务日志中查找本次识别。

缺少文件、空文件或无法解码时返回 HTTP 422，错误体包含 `errorCode`、`errorMsg` 和 `logId`。多个模块可同时提交请求，服务依次使用同一份模型处理上传的文档。

需要 Markdown 引用的图像数据或 PaddleX 高级版面参数时，可调用 `POST /layout-parsing`。该接口接受 JSON，其中 `file` 为 Base64，`fileType` 取 `0` 表示 PDF、`1` 表示图片。逐页完整结果在 `result.layoutParsingResults` 中。图表和印章可分别通过 `useChartRecognition` 和 `useSealRecognition` 开启识别。[PaddleOCR-VL 文档](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/PaddleOCR-VL.html)
