from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _path_from_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


@dataclass(frozen=True)
class Settings:
    datasets_dir: Path
    workspace_dir: Path
    models_dir: Path

    @property
    def models_ready(self) -> bool:
        from celltrack.ysr import MODEL_FILES

        return all((self.models_dir / name).is_file() for name in MODEL_FILES)

    @property
    def results_dir(self) -> Path:
        return self.workspace_dir / "results"

    @property
    def analysis_dir(self) -> Path:
        return self.workspace_dir / "analysis"


settings = Settings(
    datasets_dir=_path_from_env("CELLTRACK_DATASETS_DIR", PROJECT_ROOT / "Datasets"),
    workspace_dir=_path_from_env("CELLTRACK_WORKSPACE_DIR", PROJECT_ROOT / "workspace"),
    models_dir=_path_from_env("CELLTRACK_MODELS_DIR", PROJECT_ROOT / "models" / "segmentation"),
)

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
SEGMENTATION_CONFIG = {"model": "YSR", "tau": 0.0417, "conf": 0.185, "imgsz": 1024}
TRACKING_CONFIG = {
    "distance_schedule": [5, 8, 12, 18, 25],
    "max_lookback": 5,
    "min_track_length": 3,
}
