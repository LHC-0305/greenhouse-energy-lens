"""Example 2: anomaly detectors, vote fusion, alert grouping, workflow state and HTML export.

Run from repository root:
  python examples/anomaly_detection_and_alerts.py

All exported files (HTML report and alert CSV) are written inside a system TemporaryDirectory only.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from greenhouse_lens.alerts.service import (  # noqa: E402
    apply_alert_update,
    ensure_alert_records,
    group_alert_events,
    merge_records_into_events,
)
from greenhouse_lens.analytics.anomaly import DetectorConfig, run_anomaly_detection  # noqa: E402
from greenhouse_lens.analytics.attribution import fit_driver_attribution  # noqa: E402
from greenhouse_lens.data.generator import generate_synthetic_data  # noqa: E402
from greenhouse_lens.export_service import build_detection_csv, build_html_report  # noqa: E402
from greenhouse_lens.reporting import to_csv_bytes  # noqa: E402


def main() -> int:
    """Run anomaly detection walkthrough and verify confusion-metric hand checks."""
    df = generate_synthetic_data(preset="winter", days=45, area_m2=1000.0, seed=42)
    det = run_anomaly_detection(df, DetectorConfig(strategy="vote"))

    print("=== 示例 2：三路异常检测、投票融合与预警流转（合成演示数据，非实测） ===")
    print(
        f"合成注入异常真值小时数：{int(df['synthetic_anomaly_flag'].sum())} h（仅供事后评分，不进入模型特征）"
    )
    for _, r in det.metrics.iterrows():
        # Hand-check Precision / Recall / F1 from integer confusion counts (unrounded values).
        tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
        p_hand = tp / (tp + fp) if tp + fp else 0.0
        r_hand = tp / (tp + fn) if tp + fn else 0.0
        f1_hand = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        assert abs(r["precision"] - p_hand) < 1e-12
        assert abs(r["recall"] - r_hand) < 1e-12
        assert abs(r["f1"] - f1_hand) < 1e-12
        print(
            f"  {r['method_label']:<14} TP={tp:>2} FP={fp:>2} FN={fn:>2}  "
            f"P={p_hand:.3f} R={r_hand:.3f} F1={f1_hand:.3f}"
        )

    events = group_alert_events(det.data, area_m2=1000.0, merge_gap_hours=0)
    records = ensure_alert_records(events, None)
    if not events.empty:
        eid = str(events.iloc[0]["event_id"])
        from datetime import datetime

        records2 = apply_alert_update(
            records,
            eid,
            "跟进中",
            "演示值班员",
            "示例巡检记录（内存演示）",
            now=datetime(2026, 1, 20, 10, 0, 0),
        )
        assert records2[eid]["status"] == "跟进中"
        assert records[eid]["status"] == "待确认"  # pure function: original dict never mutated
        merged = merge_records_into_events(events, records2)
        assert str(merged.loc[merged["event_id"] == eid, "status"].iloc[0]) == "跟进中"

    print(
        f"聚合预警事件数：{len(events)} 条；风险等级最高事件：{events.iloc[0]['primary_type']}（风险指数 {events.iloc[0]['risk_index']:.1f}）"
    )

    attr = fit_driver_attribution(df, seed=42)
    html_bytes = build_html_report(
        raw_source=df,
        display_df=det.data,
        detection=det,
        attribution=attr,
        area_m2=1000.0,
        carbon_factor=0.55,
        source_note="示例2合成演示数据（非实测）",
    )
    assert b"data:image/png;base64," in html_bytes
    assert b"<script src=" not in html_bytes.lower()

    with tempfile.TemporaryDirectory(prefix="gel_example2_") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "report.html").write_bytes(html_bytes)
        (tmp_path / "detection.csv").write_bytes(build_detection_csv(det.data))
        (tmp_path / "events.csv").write_bytes(to_csv_bytes(events))
        back_csv = pd.read_csv(tmp_path / "detection.csv")
        assert len(back_csv) == len(det.data)
        assert not any(c.startswith("synthetic_anomaly") for c in back_csv.columns)
        print(
            f"导出校验通过（临时目录内 HTML {len(html_bytes) // 1024} KB、明细 CSV {len(back_csv)} 行、"
            f"事件 CSV {len(events)} 行；退出自动清理）：{tmp_path}"
        )
    print("临时目录已自动清理，仓库内未留下任何 CSV/XLSX/HTML 产物。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
