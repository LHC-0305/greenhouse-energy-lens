"""Example 1: end-to-end synthetic energy KPI, conservation check and Ridge attribution bridge.

Run from repository root:
  python examples/quickstart_energy_attribution.py

Exports (CSV/Excel) are written only into a system TemporaryDirectory and removed automatically on
exit — this script never leaves data files inside the repository tree (clean-room requirement).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from greenhouse_lens.analytics.attribution import (  # noqa: E402
    build_decomposition_waterfall,
    fit_driver_attribution,
)
from greenhouse_lens.analytics.kpis import compute_kpis, end_use_summary  # noqa: E402
from greenhouse_lens.config import ENERGY_COMPONENT_COLUMNS  # noqa: E402
from greenhouse_lens.data.generator import generate_synthetic_data  # noqa: E402
from greenhouse_lens.export_service import build_summary_workbook  # noqa: E402
from greenhouse_lens.reporting import to_csv_bytes  # noqa: E402


def main() -> int:
    """Run deterministic attribution walkthrough with exact hand-check assertions."""
    df = generate_synthetic_data(preset="winter", days=30, area_m2=1000.0, seed=42)
    kpi = compute_kpis(df, area_m2=1000.0, carbon_factor_kg_per_kwh=0.55)
    eu = end_use_summary(df)
    assert eu is not None

    # 1) Accounting conservation hand-check: sum of 6 end uses == total meter energy.
    comp_sum = float(df[ENERGY_COMPONENT_COLUMNS].sum().sum())
    total_kwh = float(df["energy_total_kwh"].sum())
    max_diff = float(
        (df[ENERGY_COMPONENT_COLUMNS].sum(axis=1) - df["energy_total_kwh"]).abs().max()
    )
    assert abs(comp_sum - total_kwh) < 1e-6, "分项累计电量与总电量不守恒"
    assert abs(kpi["energy_intensity_kwh_m2"] - total_kwh / 1000.0) < 1e-12

    # 2) Ridge attribution and additive bridge closure on held-out last 20% positions.
    attr = fit_driver_attribution(df, seed=42)
    n = len(df)
    n_test = min(max(24, int(n * 0.2)), n - 48)
    pos = np.arange(n - n_test, n)
    wf_table, wf_sum = build_decomposition_waterfall(attr, df, pos)
    lhs = wf_sum["reference_prediction_kwh"] + wf_sum["driver_net_effect_kwh"]
    assert abs(lhs - wf_sum["model_prediction_kwh"]) < 1e-9
    assert (
        abs(
            wf_sum["model_prediction_kwh"] + wf_sum["residual_mean_kwh"] - wf_sum["actual_mean_kwh"]
        )
        < 1e-9
    )

    print("=== 示例 1：能耗核算守恒与 Ridge 驱动归因（合成演示数据，非实测） ===")
    print(f"样本：{len(df)} 小时（冬季 30 天，1000 m²，seed=42）")
    print(
        f"总电量 {total_kwh:,.2f} kWh = 6 分项加总 {comp_sum:,.2f} kWh "
        f"（最大逐时偏差 {max_diff:.2e} kWh）"
    )
    print(
        f"单位面积强度 {kpi['energy_intensity_kwh_m2']:.3f} kWh/m²，估算碳排放 {kpi['carbon_tonnes_estimate']:.3f} tCO₂"
    )
    print(
        f"留出集（后 {n_test} h）归因精度：R²={attr.metrics['test_r2']:.4f}，"
        f"MAE={attr.metrics['test_mae_kwh']:.3f} kWh，CV MAE={attr.metrics['cv_mae_mean_kwh']:.3f} kWh"
    )
    print(
        f"桥接手算闭合：{wf_sum['reference_prediction_kwh']:.3f} + {wf_sum['driver_net_effect_kwh']:+.3f} "
        f"= {wf_sum['model_prediction_kwh']:.3f}（模型预测），残差 {wf_sum['residual_mean_kwh']:+.3f} "
        f"闭合至实际 {wf_sum['actual_mean_kwh']:.3f} kWh"
    )
    top3 = attr.permutation_importance.sort_values("importance_mean_kwh", ascending=False).head(3)
    print("置换重要性 Top3 驱动组：")
    for _, r in top3.iterrows():
        print(f"  - {r['group']}：打乱后 MAE 增量 +{r['importance_mean_kwh']:.3f} kWh")

    # 3) Export into system temp dir only, read back to verify integrity, auto-clean on exit.
    with tempfile.TemporaryDirectory(prefix="gel_example1_") as tmp:
        tmp_path = Path(tmp)
        csv_bytes = to_csv_bytes(wf_table)
        (tmp_path / "bridge.csv").write_bytes(csv_bytes)
        back = pd.read_csv(tmp_path / "bridge.csv")
        assert len(back) == len(wf_table)

        # Minimal workbook export via real service using lightweight detection frame stand-in metrics.
        det_metrics = pd.DataFrame([{"method": "demo", "flagged_hours": 0}])
        xlsx_bytes = build_summary_workbook(
            raw_source=df,
            display_df=df,
            detection_metrics=det_metrics,
            attribution=attr,
            area_m2=1000.0,
            carbon_factor=0.55,
            source_note="示例1合成演示数据（非实测）",
            analysis_start=pd.Timestamp(df["timestamp"].iloc[0]),
            analysis_end_exclusive=pd.Timestamp(df["timestamp"].iloc[-1]) + pd.Timedelta(hours=1),
        )
        (tmp_path / "summary.xlsx").write_bytes(xlsx_bytes)
        sheets = pd.read_excel(tmp_path / "summary.xlsx", sheet_name=None)
        assert "核心KPI" in sheets and "归因模型指标" in sheets
        print(f"导出回读校验通过（临时目录内 {len(sheets)} 个工作表，退出后自动删除）：{tmp_path}")

    print("临时目录已自动清理，仓库内未留下任何 CSV/XLSX 数据文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
