import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = os.environ.get("MATCHBENCH_MODEL_DIR", str(BASE_DIR / "models"))
DATA_PATH = BASE_DIR / "data" / "test.jsonl"
IMAGE_DIR = os.environ.get("MATCHBENCH_IMAGE_DIR", str(BASE_DIR / "data" / "img"))
RESULT_DIR = {
    "base": os.path.join(BASE_DIR, "results", "base"),
    "ft": os.path.join(BASE_DIR, "results", "ft"),
    "test": os.path.join(BASE_DIR, "results", "test")
}
ROLE_PROMPT = (
    "You are an expert in visual rule matching. Given a textual instruction "
    "and an image displaying one problem figure with four visual answer options (A, B, C, D), "
    "identify the correct option. Respond with only one letter (A/B/C/D) without explanation.\n"
)