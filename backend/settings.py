from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights"
RESULTS = ROOT / "results"

SCALE = 4
TILE = 400
TILE_PAD = 32
HALF = True

DEBLUR_TILE = 384
DEBLUR_OVERLAP = 32
