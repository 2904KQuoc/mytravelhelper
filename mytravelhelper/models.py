"""Load (and cache) Hugging Face pipelines that run locally on CPU."""
from functools import lru_cache

from huggingface_hub import HfApi, snapshot_download
from transformers import pipeline
from transformers.utils import logging as hf_logging

from . import config

hf_logging.set_verbosity_error()   # hide load reports / harmless warnings
hf_logging.disable_progress_bar()

# Weight formats we never need (TensorFlow, Flax, ONNX, ...).
_IGNORE_PATTERNS = [
    "*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite", "tf_model*",
    "flax_model*", "rust_model*", "onnx/*", "coreml/*", "openvino/*",
]
_WEIGHT_SUFFIXES = (".safetensors", ".bin")


def _weight_files(repo_id: str) -> list:
    """Return (filename, size_in_bytes) for the PyTorch weight files of a repo."""
    info = HfApi().model_info(repo_id, files_metadata=True)
    files = [(s.rfilename, s.size or 0) for s in info.siblings
             if s.rfilename.endswith(_WEIGHT_SUFFIXES) and "/" not in s.rfilename]
    has_safetensors = any(name.endswith(".safetensors") for name, _ in files)
    if has_safetensors:  # keep only one format to avoid a double download
        files = [f for f in files if f[0].endswith(".safetensors")]
    return files


def model_size_mb(repo_id: str) -> float:
    """Size of the weights that will actually be downloaded, in MB."""
    return round(sum(size for _, size in _weight_files(repo_id)) / 1024**2, 1)


def download_model(repo_id: str) -> str:
    """Download one model into the local Hugging Face cache; return its path."""
    ignore = list(_IGNORE_PATTERNS)
    if any(name.endswith(".safetensors") for name, _ in _weight_files(repo_id)):
        ignore.append("*.bin")
    return snapshot_download(repo_id, ignore_patterns=ignore)


def download_all() -> dict:
    """Download every model used by the app. Returns {key: local_path}."""
    return {key: download_model(repo) for key, repo in config.ALL_MODELS.items()}


@lru_cache(maxsize=None)
def get_pipeline(task: str, model: str, **kwargs):
    """Create a pipeline once per process (device=-1 -> CPU)."""
    return pipeline(task, model=model, device=-1, **kwargs)


def sentiment_pipe():
    return get_pipeline("text-classification", config.SENTIMENT_MODEL)


def absa_pipe():
    return get_pipeline("text-classification", config.ABSA_MODEL)


def zero_shot_pipe():
    return get_pipeline("zero-shot-classification", config.ZERO_SHOT_MODEL)


def ner_pipe():
    return get_pipeline("token-classification", config.NER_MODEL,
                        aggregation_strategy="simple")
