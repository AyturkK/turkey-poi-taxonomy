from pathlib import Path

# paths.py -> core -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESOURCES_DIR = PROJECT_ROOT / "resources"

DATA_DIR = PROJECT_ROOT / "data"

MODELS_DIR = RESOURCES_DIR / "models"
