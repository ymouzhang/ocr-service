# ocr-service

供业务模块调用的 macOS HTTP 服务。上传图片或多页 PDF 后，同一请求返回逐页 Markdown、文字区域及其坐标。文档在 Apple Silicon Mac 上处理，PP-DocLayoutV4 在 CPU 上分析版面，MLX 在 Apple GPU 上运行 PaddleOCR-VL-1.8 官方权重。[ModelScope 模型卡](https://modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8)

## HTTP 接口

默认地址为 `http://127.0.0.1:8866`。在交互文档中打开 `POST /v1/ocr`，选择 **Try it out** 即可上传文件。其他模块可使用 OpenAPI 描述生成客户端。[交互式文档](http://127.0.0.1:8866/docs) · [OpenAPI 描述](http://127.0.0.1:8866/openapi.json)

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/v1/ocr` | 提交 `multipart/form-data`，必填字段 `file` 为图片或 PDF 的二进制内容 |
| GET | `/readyz` | 查询文档服务和 MLX 模型是否就绪，成功返回 `{"status":"ready","model":"PaddleOCR-VL-1.8"}` |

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

缺少文件、空文件或无法解码时返回 HTTP 422，错误体包含 `errorCode`、`errorMsg` 和 `logId`。模型暂不可用时，`/readyz` 返回 HTTP 503。多个模块可同时提交请求，服务依次使用同一份模型处理上传的文档。

需要 Markdown 引用的图像数据或 PaddleX 高级版面参数时，可调用 `POST /layout-parsing`。该接口接受 JSON，其中 `file` 为 Base64，`fileType` 取 `0` 表示 PDF、`1` 表示图片。逐页完整结果在 `result.layoutParsingResults` 中。图表和印章可分别通过 `useChartRecognition` 和 `useSealRecognition` 开启识别。MLX 使用模型预处理器的像素范围，忽略请求里的 `minPixels` 和 `maxPixels`。[PaddleOCR-VL 文档](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/PaddleOCR-VL.html)

## 安装与运行

在装有 Python 3 和 uv 的 Apple Silicon Mac 上，双击项目中的 **install.command**。首次安装需要联网获取依赖和约 2.1 GB 的模型文件，安装程序会复用已有权重。看到“服务已就绪”后即可关闭安装窗口。

服务以当前用户的 LaunchAgent 注册在 `~/Library/LaunchAgents/local.ocr-service.plist`。macOS 在该用户登录时启动服务，并在进程意外退出后重新启动。运行代码、依赖和模型存放在 `~/Library/Application Support/ocr-service/`，日志位于 `~/Library/Logs/ocr-service/service.log`。[Apple 后台服务说明](https://developer.apple.com/library/archive/documentation/MacOSX/Conceptual/BPSystemStartup/Chapters/CreatingLaunchdJobs.html)

其他模块在同一台 Mac 上使用默认地址即可。跨主机调用时，把项目 `config.json` 中的 `host` 改为这台 Mac 的局域网地址，再次打开安装程序。调用方使用该地址和配置的 `port`。同一安装入口也用于更新服务版本。
