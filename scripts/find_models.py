"""Search the Hugging Face Hub for candidate models with huggingface_hub.

Usage:  python scripts/find_models.py
"""
from huggingface_hub import HfApi

SEARCHES = [
    # (task / pipeline_tag, optional keyword in the model name)
    ("text-classification", "sentiment"),
    ("text-classification", "absa"),
    ("zero-shot-classification", None),
    ("token-classification", "ner"),
]


def top_models(task: str, keyword: str = None, limit: int = 5) -> list:
    api = HfApi()
    models = api.list_models(pipeline_tag=task, search=keyword,
                             sort="downloads", limit=limit)
    return [(m.id, m.downloads) for m in models]


if __name__ == "__main__":
    for task, keyword in SEARCHES:
        print(f"\n== {task} | search='{keyword}' ==")
        for model_id, downloads in top_models(task, keyword):
            print(f"{downloads:>12,}  {model_id}")
