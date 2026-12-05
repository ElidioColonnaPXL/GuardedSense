from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
DATASETS_FILE = ROOT / "datasets" / "datasets.yml"
TEMPLATE_DIR = ROOT / "templates" / "model"
README = ROOT / "README.md"
