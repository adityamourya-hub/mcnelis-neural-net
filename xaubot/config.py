"""Research settings. The cost numbers are my assumptions, not broker quotes."""

from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Config:
    symbol: str = "XAU_USD"
    timeframe: str = "M15"
    bar_minutes: int = 15
    horizon: int = 1
    min_train: int = 3000
    train_window: int = 12000
    test_size: int = 960
    gap: int = 2
    seed: int = 17
    max_iter: int = 120
    model_names: tuple = ("zero", "ridge", "mlp", "jump", "regime", "pca_ridge", "autoencoder_ridge")
    spread_bps: float = 2.0
    slippage_bps: float = 0.5
    edge_buffer_bps: float = 1.0
    probability_threshold: float = 0.55
    max_exposure: float = 1.0
    drawdown_halt: float = 0.10
    vol_floor_bps: float = 2.0
    target_abs_bps: float = 8.0
    event_before_minutes: int = 30
    event_after_minutes: int = 15
    require_events_for_latest: bool = True
    max_age_minutes: int = 5
    max_feature_zscore: float = 8.0
    min_oos_observations: int = 1000

    def __post_init__(self):
        if self.symbol != "XAU_USD" or self.timeframe != "M15" or self.bar_minutes != 15:
            raise ValueError("This build is configured for XAU_USD spot M15; instrument/timeframe substitution is rejected.")
        if self.horizon != 1:
            raise ValueError("The integrated simulator supports one M15 holding interval. Use research APIs for other horizons.")
        if self.min_train < 100 or self.train_window < self.min_train or self.test_size < 10:
            raise ValueError("Invalid training/test window sizes.")
        if self.gap < self.horizon + 1:
            raise ValueError("gap must be at least horizon + 1 for purged next-open labels.")
        if self.max_iter < 10 or self.max_iter > 2000:
            raise ValueError("max_iter must be between 10 and 2000.")
        allowed = {"zero", "ridge", "mlp", "jump", "regime", "pca_ridge", "autoencoder_ridge", "rbf_ridge"}
        if len(self.model_names) != len(set(self.model_names)) or not set(self.model_names) <= allowed:
            raise ValueError("Unknown or duplicate model name.")
        if not {"zero", "ridge"} <= set(self.model_names):
            raise ValueError("Both zero and ridge baselines are required.")
        if not (set(self.model_names) - {"zero", "ridge"}):
            raise ValueError("At least one predeclared nonlinear candidate is required.")
        values = [self.spread_bps, self.slippage_bps, self.edge_buffer_bps, self.max_exposure,
                  self.drawdown_halt, self.vol_floor_bps, self.target_abs_bps, self.probability_threshold]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Numeric settings must be finite.")
        if min(self.spread_bps, self.slippage_bps, self.edge_buffer_bps) < 0:
            raise ValueError("Cost assumptions cannot be negative.")
        if not (0 < self.max_exposure <= 1 and 0 < self.drawdown_halt < 1):
            raise ValueError("Research exposure must be in (0,1]; drawdown halt in (0,1).")
        if not (0.5 < self.probability_threshold < 1) or min(self.vol_floor_bps, self.target_abs_bps) <= 0:
            raise ValueError("Invalid probability or volatility settings.")
        if min(self.event_before_minutes, self.event_after_minutes) < 0:
            raise ValueError("Event windows cannot be negative.")
        if self.max_age_minutes <= 0 or self.min_oos_observations <= 0 or self.max_feature_zscore <= 0:
            raise ValueError("Invalid data-quality/evidence threshold.")

    def to_dict(self):
        return asdict(self)


def load_config(path=None):
    if path is None:
        return Config()
    obj = json.loads(Path(path).read_text())
    unknown = set(obj) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(unknown)))
    if "model_names" in obj:
        obj["model_names"] = tuple(obj["model_names"])
    return Config(**obj)


def demo_config():
    """Deliberately smaller compute budget for labeled synthetic checks only."""
    return Config(min_train=500, train_window=1000, test_size=240, max_iter=80,
                  min_oos_observations=1000)
