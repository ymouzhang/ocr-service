"""向本机 OCR 服务提交图片或 PDF，按页输出 Markdown。"""

import argparse
import base64
import json
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


def recognize(path, port, include_images):
    data = path.read_bytes()
    payload = {
        "file": base64.b64encode(data).decode("ascii"),
        "fileType": 0 if b"%PDF-" in data[:1024] else 1,
        "visualize": False,
        "returnMarkdownImages": include_images,
    }
    request = Request(
        f"http://127.0.0.1:{port}/layout-parsing",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=1800) as response:
        return json.load(response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="本地图片或 PDF 文件")
    parser.add_argument("--port", type=int, default=8866)
    parser.add_argument("--json", action="store_true", help="输出完整的结构化响应")
    args = parser.parse_args()
    try:
        result = recognize(args.file, args.port, include_images=args.json)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            pages = result["result"]["layoutParsingResults"]
            print("\n\n".join(page["markdown"]["text"] for page in pages))
    except HTTPError as exc:
        sys.exit(f"OCR 请求失败（HTTP {exc.code}）：{exc.read().decode(errors='replace')}")
    except URLError as exc:
        sys.exit(f"连接本机 OCR 服务失败，请检查服务端口 {args.port}。{exc.reason}")
    except OSError as exc:
        sys.exit(str(exc))
