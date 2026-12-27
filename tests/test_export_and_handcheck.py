"""Hand-check KPI/accounting identities, export roundtrip safety, CJK figures and docstrings."""

from __future__ import annotations

import inspect
import io
import os
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import pytest

from greenhouse_lens import benchmark, export_service, plots, reporting
from greenhouse_lens.alerts import service as alert_service
from greenhouse_lens.analytics import anomaly as anomaly_mod
from greenhouse_lens.analytics import attribution as attr_mod
from greenhouse_lens.analytics import kpis as kpi_mod
from greenhouse_lens.config import ENERGY_COMPONENT_COLUMNS
from greenhouse_lens.data import features as feat_mod
from greenhouse_lens.export_service import (
    build_detection_csv,
    build_html_report,
    build_summary_workbook,
)
from greenhouse_lens.reporting import to_csv_bytes, to_excel_bytes

ROOT = Path(__file__).resolve().parents[1]


def test_kpi_formulas_hand_calculated_on_toy_data():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=4, freq="h"),
            "energy_total_kwh": [10.0, 20.0, 30.0, 40.0],
            "indoor_temp_c": [18.0, 21.0, 25.0, 23.0],
            "target_temp_c": [20.0, 20.0, 20.0, 20.0],
        }
    )
    # Deviations: 2.0, 1.0, 5.0, 3.0 -> within ±2.0 band: first 2 of 4 hours = 50%.
    det_like = df.assign(
        anomaly_flag=[False, True, True, False],
        expected_energy_kwh=[10.0, 14.0, 35.0, 38.0],
    )
    k = kpi_mod.compute_kpis(
        det_like, det_like, area_m2=200.0, carbon_factor_kg_per_kwh=0.5, comfort_band_c=2.0
    )
    assert k["total_energy_kwh"] == pytest.approx(100.0)
    assert k["mean_hourly_kwh"] == pytest.approx(25.0)
    assert k["peak_hourly_kwh"] == pytest.approx(40.0)
    assert k["energy_intensity_kwh_m2"] == pytest.approx(0.5)  # 100 / 200
    assert k["carbon_tonnes_estimate"] == pytest.approx(0.05)  # 100 * 0.5 / 1000
    assert k["comfort_share_pct"] == pytest.approx(50.0)
    assert k["anomaly_hours"] == 2
    # Excess on flagged hours: max(0, 20-14)=6 + max(0, 30-35)=0 -> 6 kWh (never negative).
    assert k["estimated_excess_kwh"] == pytest.approx(6.0)


def test_synthetic_end_use_conservation_and_share_sum(winter_df):
    hourly_diff = (
        winter_df[ENERGY_COMPONENT_COLUMNS].sum(axis=1) - winter_df["energy_total_kwh"]
    ).abs()
    assert float(hourly_diff.max()) < 1e-9
    summary = kpi_mod.end_use_summary(winter_df)
    assert summary is not None
    assert float(summary["total_kwh"].sum()) == pytest.approx(
        float(winter_df["energy_total_kwh"].sum()), abs=0.15
    )
    assert float(summary["share_pct"].sum()) == pytest.approx(100.0, abs=0.05)


def test_confusion_metrics_exactly_match_hand_formula(winter_detection):
    m = winter_detection.metrics
    for _, r in m.iterrows():
        tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
        assert r["flagged_hours"] == tp + fp
        assert r["precision"] == pytest.approx(tp / (tp + fp) if tp + fp else 0.0, abs=1e-12)
        assert r["recall"] == pytest.approx(tp / (tp + fn) if tp + fn else 0.0, abs=1e-12)
        assert r["f1"] == pytest.approx(
            2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, abs=1e-12
        )
    # Monotonicity of vote thresholds on vote_count: >=1 >= >=2 >= >=3 flagged counts.
    vc = winter_detection.data["vote_count"].to_numpy()
    assert int((vc >= 1).sum()) >= int((vc >= 2).sum()) >= int((vc >= 3).sum())


def test_waterfall_bridge_closes_and_alert_workflow_pure(
    winter_attribution, winter_df, winter_detection
):
    from greenhouse_lens.alerts.service import (
        apply_alert_update,
        ensure_alert_records,
        group_alert_events,
    )
    from greenhouse_lens.analytics.attribution import build_decomposition_waterfall

    pos = np.arange(len(winter_df) - 216, len(winter_df))
    wf, summary = build_decomposition_waterfall(winter_attribution, winter_df, pos)
    assert (
        abs(
            summary["reference_prediction_kwh"]
            + summary["driver_net_effect_kwh"]
            - summary["model_prediction_kwh"]
        )
        < 1e-9
    )
    assert (
        abs(
            summary["model_prediction_kwh"]
            + summary["residual_mean_kwh"]
            - summary["actual_mean_kwh"]
        )
        < 1e-9
    )
    assert len(wf) == 12
    assert "未解释残差均值" in wf["label"].tolist()

    events = group_alert_events(winter_detection.data, area_m2=1000.0)
    rec1 = ensure_alert_records(events, None)
    if not events.empty:
        eid = str(events.iloc[0]["event_id"])
        rec2 = apply_alert_update(
            rec1,
            eid,
            "已关闭",
            "复核员",
            "演示已复核",
            now=pd.Timestamp("2026-01-20 08:00:00").to_pydatetime(),
        )
        assert rec1[eid]["status"] == "待确认"  # original untouched (pure function)
        assert rec2[eid]["status"] == "已关闭"


def test_csv_and_excel_formula_injection_and_roundtrip():
    df = pd.DataFrame(
        {"文本": ["正常", "=1+1", "+x", "-2+3", "@y"], "负数": [-5.0, -1.2, -0.5, 0.0, 3.0]}
    )
    cb = to_csv_bytes(df)
    assert cb.startswith(b"\xef\xbb\xbf")
    back = pd.read_csv(io.BytesIO(cb))
    assert back["文本"].tolist() == ["正常", "'=1+1", "'+x", "'-2+3", "'@y"]
    assert back["负数"].tolist() == [-5.0, -1.2, -0.5, 0.0, 3.0]  # numeric negatives untouched

    sheets = {
        "非法字符/测试[超长表名]自动截断与去重测试": df,
        "非法字符-测试(超长表名)自动截断与去重测试": df,
    }
    xb = to_excel_bytes(sheets)
    wb = openpyxl.load_workbook(io.BytesIO(xb), data_only=False)
    assert len(wb.sheetnames) == 2 and len(set(wb.sheetnames)) == 2
    for name in wb.sheetnames:
        assert len(name) <= 31
        assert not any(ch in name for ch in "[]:*?/\\")
        ws = wb[name]
        assert ws.freeze_panes == "A2"
        assert ws["A3"].value == "'=1+1"
        assert ws["B2"].value == -5.0


def test_summary_workbook_and_detection_csv_never_leak_ground_truth(
    winter_df, winter_detection, winter_attribution
):
    xb = build_summary_workbook(
        raw_source=winter_df,
        display_df=winter_detection.data,
        detection_metrics=winter_detection.metrics,
        attribution=winter_attribution,
        area_m2=1000.0,
        carbon_factor=0.55,
        source_note="测试合成演示数据（非实测）",
        analysis_start=pd.Timestamp(winter_df["timestamp"].min()),
        analysis_end_exclusive=pd.Timestamp(winter_df["timestamp"].max()) + pd.Timedelta(hours=1),
    )
    tables = pd.read_excel(io.BytesIO(xb), sheet_name=None)
    assert {"核心KPI", "分项能耗结构", "异常检测指标", "归因模型指标", "预警事件清单"}.issubset(
        set(tables)
    )
    for name, t in tables.items():
        assert not any(str(c).startswith("synthetic_anomaly") for c in t.columns), (
            f"sheet {name} 泄漏标签列"
        )

    csv_b = build_detection_csv(winter_detection.data)
    detail = pd.read_csv(io.BytesIO(csv_b))
    assert len(detail) == len(winter_df)
    assert not any(c.startswith("synthetic_anomaly") for c in detail.columns)


def test_html_report_xss_self_contained_deterministic_and_figures_closed(
    winter_df, winter_detection, winter_attribution
):
    before = set(plt.get_fignums())
    h1 = build_html_report(
        winter_df,
        winter_detection.data,
        winter_detection,
        winter_attribution,
        1000.0,
        0.55,
        "合成演示数据 <script>alert(1)</script>",
    )
    h2 = build_html_report(
        winter_df,
        winter_detection.data,
        winter_detection,
        winter_attribution,
        1000.0,
        0.55,
        "合成演示数据 <script>alert(1)</script>",
    )
    assert set(plt.get_fignums()) == before, "HTML 报告构建泄漏了未关闭的 matplotlib figure"
    assert h1 == h2  # deterministic offline bytes
    text = h1.decode("utf-8")
    assert "<script>alert(1)</script>" not in text
    assert "&lt;script&gt;" in text
    assert 'src="data:image/png;base64,' in text
    assert "<script src=" not in text.lower()
    assert 'rel="stylesheet"' not in text.lower()

    # Missing values displayed as em-dash, never misleading 0.
    tbl = reporting.dataframe_to_html_table(pd.DataFrame({"精度": [0.97, np.nan]}))
    assert "<td>—</td>" in tbl and "<td>0.9700</td>" in tbl


def test_static_figures_cjk_and_no_breakdown_fallback(
    winter_df, winter_detection, winter_attribution
):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plt.rcdefaults()  # wipe font settings to prove fig builders configure fonts themselves
        f1 = plots.fig_energy_overview(winter_df, "合成演示数据测试")
        f2 = plots.fig_attribution_decomposition(
            winter_attribution, winter_df, np.arange(864, 1080), "合成演示数据测试"
        )
        f3 = plots.fig_anomaly_performance(winter_detection, "合成演示数据测试")
        f4 = plots.fig_counterfactual_scenario(
            pd.DataFrame(
                {"model_baseline_kwh": np.ones(72), "model_scenario_kwh": np.ones(72) * 1.1}
            ),
            pd.DataFrame(
                [{"preset": "winter", "delta_mean_kwh_per_hour": 6.0, "ood_row_share_pct": 17.5}]
            ),
            "合成演示数据测试",
        )
        no_bd = winter_df.drop(columns=ENERGY_COMPONENT_COLUMNS)
        f5 = plots.fig_energy_overview(no_bd, "无分项电表外部数据测试")
        figs = [f1, f2, f3, f4, f5]
        try:
            for f in figs:
                buf = io.BytesIO()
                f.savefig(buf, format="png", dpi=90)
                assert buf.getbuffer().nbytes > 10_000
        finally:
            for f in figs:
                plt.close(f)
        plt.close("all")
    glyph_warns = [
        str(w.message)
        for w in caught
        if "Glyph" in str(w.message) or "missing from font" in str(w.message)
    ]
    assert not glyph_warns, f"静态图出现中文字体缺字告警（豆腐块）：{glyph_warns[:3]}"
    assert set(plt.get_fignums()) == set()


@pytest.mark.parametrize(
    "module",
    [
        kpi_mod,
        attr_mod,
        anomaly_mod,
        feat_mod,
        alert_service,
        reporting,
        plots,
        benchmark,
        export_service,
    ],
    ids=lambda m: m.__name__,
)
def test_public_functions_have_docstrings(module):
    for name, obj in inspect.getmembers(module):
        if name.startswith("_"):
            continue
        if inspect.isfunction(obj) and obj.__module__ == module.__name__:
            doc = (inspect.getdoc(obj) or "").strip()
            assert len(doc) >= 10, f"{module.__name__}.{name} 缺少函数 docstring（长度 {len(doc)}）"


def test_examples_run_cleanly_and_leave_no_data_files_in_repo(tmp_path):
    before = {p for p in ROOT.rglob("*") if p.is_file() and ".venv" not in p.parts}
    env = dict(
        os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"
    )
    for rel in (
        "examples/quickstart_energy_attribution.py",
        "examples/anomaly_detection_and_alerts.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(ROOT / rel)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
        assert proc.returncode == 0, f"{rel} 运行失败：\n{proc.stdout}\n{proc.stderr}"
        assert "临时目录已自动清理" in proc.stdout

    after = {
        p
        for p in ROOT.rglob("*")
        if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts
    }
    new_files = {
        p.relative_to(ROOT)
        for p in after - before
        if "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
    }
    assert not new_files, f"运行 examples 在仓库内产生了新文件：{new_files}"


def test_app_download_center_renders_excel_csv_and_html_for_all_modes(app_at):
    at = app_at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("05 情景推演与数据")
    at.run()
    assert not at.exception

    labels = [db.label for db in at.download_button]
    assert any("分析汇总 Excel" in lb for lb in labels)
    assert any("逐时检测明细 CSV" in lb for lb in labels)

    _checkbox = next(cb for cb in at.checkbox if cb.label.startswith("生成离线图文 HTML 分析报告"))
    _checkbox.set_value(True)
    at.run(timeout=240)
    assert not at.exception, f"默认数据生成 HTML 报告异常：{at.exception}"
    assert any(db.label == "下载自包含 HTML 分析报告" for db in at.download_button)
    assert not any("生成失败" in str(e.value) for e in at.error)

    # Switch to 48-row external template (attribution skipped -> HTML degrades to 2 figures).
    from greenhouse_lens.ui.common import template_sample_csv_bytes

    _radio = next(r for r in at.sidebar.radio if r.label == "数据来源")
    _radio.set_value("导入外部 CSV")
    at.run()
    at.file_uploader[0].set_value(("sample48.csv", template_sample_csv_bytes(), "text/csv"))
    at.run(timeout=240)
    assert not at.exception
    labels2 = [db.label for db in at.download_button]
    assert any("分析汇总 Excel" in lb for lb in labels2)
    assert "下载自包含 HTML 分析报告" in labels2


def test_excel_nan_cells_and_raw_df_workbook_safe(winter_df):
    messy = pd.DataFrame(
        {
            "数值含缺失": [1.0, np.nan, None, -5.0],
            "文本含缺失": ["=cmd", None, np.nan, "正常文本"],
            "时间": pd.date_range("2026-01-01", periods=4, freq="h"),
        }
    )
    xb = to_excel_bytes({"混合缺失表": messy})
    wb = openpyxl.load_workbook(io.BytesIO(xb))
    assert wb.active.title == "混合缺失表"
    assert wb.active["A3"].value in (None, float("nan")) or wb.active["A3"].value is None

    # Raw generator dataframe has no anomaly_flag column -> must still export KPI & attribution.
    xb2 = build_summary_workbook(
        raw_source=winter_df,
        display_df=winter_df,
        detection_metrics=pd.DataFrame([{"method": "未运行检测", "flagged_hours": np.nan}]),
        attribution=None,
        area_m2=1000.0,
        carbon_factor=0.55,
        source_note="原始合成数据测试",
        analysis_start=pd.Timestamp(winter_df["timestamp"].min()),
        analysis_end_exclusive=pd.Timestamp(winter_df["timestamp"].max()) + pd.Timedelta(hours=1),
    )
    t2 = pd.read_excel(io.BytesIO(xb2), sheet_name=None)
    assert "核心KPI" in t2 and "分项能耗结构" in t2 and "口径与来源说明" in t2
