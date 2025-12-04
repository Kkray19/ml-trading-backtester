from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"  # optional if we later save models

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TICKER = "SPY"
START_DATE = "2010-01-01"
END_DATE = None  # uses latest available

TRAIN_FRACTION = 0.7
RANDOM_STATE = 42
PROB_THRESHOLD = 0.55  # prob(up) threshold for entering a long

