"""Shared context passed from app.py into each page renderer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from greenhouse_lens.analytics.anomaly import DetectionResult
from greenhouse_lens.analytics.attribution import AttributionResult


@dataclass
class AppContext:
    source_kind: str  # synthetic | external
    source_note: str
    dataset_key: str
    area_m2: float
    carbon_factor: float
    analysis_start: pd.Timestamp
    analysis_end_exclusive: pd.Timestamp
    source_raw: pd.DataFrame
    detection: DetectionResult
    attribution: AttributionResult | None
    import_report: dict[str, Any] | None = None
    upload_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def full_detection_df(self) -> pd.DataFrame:
        return self.detection.data

    @property
    def display_df(self) -> pd.DataFrame:
        data = self.detection.data
        mask = (data["timestamp"] >= self.analysis_start) & (
            data["timestamp"] < self.analysis_end_exclusive
        )
        return data.loc[mask]

    def positions_in_full(self, frame: pd.DataFrame) -> list[int]:
        """Map timestamps in a frame back to positional indices of the full series."""
        ts_to_pos = pd.Series(self.detection.data.index, index=self.detection.data["timestamp"])
        return ts_to_pos.reindex(pd.to_datetime(frame["timestamp"])).dropna().astype(int).tolist()
