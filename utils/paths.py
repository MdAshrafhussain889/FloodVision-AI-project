from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
UNIFIED_DIR = DATA_DIR / "unified"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DATASET_PATHS = {
    "medic": {"raw": RAW_DIR / "medic", "processed": PROCESSED_DIR / "medic"},
    "floodnet": {"raw": RAW_DIR / "floodnet", "processed": PROCESSED_DIR / "floodnet"},
    "worldfloods": {"raw": RAW_DIR / "worldfloods", "processed": PROCESSED_DIR / "worldfloods"},
    "sen1floods11": {"raw": RAW_DIR / "sen1floods11", "processed": PROCESSED_DIR / "sen1floods11"},
    "monpara": {"raw": RAW_DIR / "monpara", "processed": PROCESSED_DIR / "monpara"},
    "aifloodsense": {"raw": RAW_DIR / "aifloodsense", "processed": PROCESSED_DIR / "aifloodsense"},
    "deepflood": {"raw": RAW_DIR / "deepflood", "processed": PROCESSED_DIR / "deepflood"},
    "seadronessee": {"raw": RAW_DIR / "seadronessee", "processed": PROCESSED_DIR / "seadronessee"},
}
