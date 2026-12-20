from pathlib import Path


MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent if MODULE_DIR.name == "python" else MODULE_DIR
JSON_DIR = PROJECT_ROOT / "json"
JSON_DIR.mkdir(exist_ok=True)
