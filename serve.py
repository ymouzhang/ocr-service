"""由 Uvicorn 加载的 PaddleOCR-VL 文档服务。"""

from pathlib import Path

from modelscope_hub import HubApi
from paddlex import create_pipeline
from paddlex.inference.pipelines import load_pipeline_config
from paddlex.inference.serving.basic_serving import create_pipeline_app

from ocr_api import register_routes

MODELS = Path(__file__).resolve().parent / "models"
LAYOUT = "PP-DocLayoutV4"
RECOGNIZER = "PaddleOCR-VL-1.8"


def model_directory(name, revision, files):
    """复用项目内的完整模型，缺失文件时从指定版本补齐。"""
    directory = MODELS / name

    def matches_size(filename):
        path = directory / filename
        return path.is_file() and path.stat().st_size == files[filename]

    missing = [filename for filename in files if not matches_size(filename)]
    if missing:
        directory.mkdir(parents=True, exist_ok=True)
        HubApi().download_repo(
            f"PaddlePaddle/{name}", "model", revision=revision,
            local_dir=directory, allow_patterns=missing,
        )
        if not all(matches_size(filename) for filename in missing):
            raise RuntimeError(f"模型文件不完整，请检查 {directory}")
    return str(directory)


def create_app():
    config = load_pipeline_config(RECOGNIZER)
    config["use_queues"] = False
    config["batch_size"] = 1
    config["Serving"]["visualize"] = False
    modules = config["SubModules"]
    layout = modules["LayoutDetection"]
    layout["batch_size"] = 1
    layout["engine_config"] = {"run_mode": "paddle", "cpu_threads": 1}
    layout["model_dir"] = model_directory(
        LAYOUT, "5268ee9d77c6f938e8ae8676d357489d64ff014c", {
            "inference.yml": 1482,
            "inference.json": 1277796,
            "inference.pdiparams": 135557882,
        },
    )
    recognition = modules["VLRecognition"]
    recognition["engine"] = "transformers"
    recognition["engine_config"] = {"dtype": "float32", "trust_remote_code": False}
    recognition["model_dir"] = model_directory(
        RECOGNIZER, "401692b7da8d1ee35b2c2b68f2dc87582e01a634", {
            "inference.yml": 43,
            "args.json": 32540,
            "config.json": 2059,
            "configuration.json": 29,
            "generation_config.json": 133,
            "preprocessor_config.json": 641,
            "processor_config.json": 137,
            "chat_template.jinja": 1474,
            "special_tokens_map.json": 1152,
            "added_tokens.json": 25435,
            "tokenizer.model": 1614363,
            "tokenizer.json": 11189060,
            "tokenizer_config.json": 186948,
            "model.safetensors": 1917255968,
        },
    )
    pipeline = create_pipeline(config=config, device="cpu")
    app = create_pipeline_app(pipeline, config)
    register_routes(app, RECOGNIZER)
    return app
