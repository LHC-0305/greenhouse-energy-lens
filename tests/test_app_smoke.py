"""Headless end-to-end AppTest coverage of all five views and CSV upload flows."""

from __future__ import annotations

import pandas as pd

from greenhouse_lens.config import ENERGY_COMPONENT_COLUMNS, EXTERNAL_BADGE, SYNTHETIC_BADGE
from greenhouse_lens.data.generator import generate_synthetic_data
from greenhouse_lens.ui.common import (
    PAGE_LABELS,
    exportable_source_frame,
    template_sample_csv_bytes,
    to_utf8_csv_bytes,
)


def _select_by_label(widgets, label: str):
    for w in widgets:
        if getattr(w, "label", None) == label:
            return w
    raise AssertionError(
        f"Widget with label {label!r} not found among {[getattr(w, 'label', None) for w in widgets]}"
    )


def _all_text_values(at) -> str:
    parts: list[str] = []
    for collection in (at.markdown, at.caption, at.warning, at.info, at.success, at.error):
        parts.extend(str(el.value) for el in collection)
    return "\n".join(parts)


def test_default_overview_renders_and_discloses_synthetic(app_at):
    at = app_at.run()
    assert not at.exception
    nav = at.sidebar.radio[0]
    assert list(nav.options) == PAGE_LABELS
    text = _all_text_values(at)
    assert SYNTHETIC_BADGE in text
    assert "开源边界" in text
    assert len(at.metric) >= 5
    assert len(at.get("plotly_chart")) >= 3

    # Switch bottom environment panel modes without errors.
    panel = _select_by_label(at.radio, "底部环境联动面板")
    panel.set_value("湿度与 CO₂")
    at.run()
    assert not at.exception


def test_all_five_pages_and_secondary_controls_render(app_at):
    at = app_at.run()
    assert not at.exception

    # Attribution page: switch decomposition granularity.
    at.sidebar.radio[0].set_value("02 能耗归因")
    at.run()
    assert not at.exception
    _select_by_label(at.radio, "分解粒度").set_value("指定日期全天均值")
    at.run()
    assert not at.exception

    # Anomaly page: download available, metrics present.
    at.sidebar.radio[0].set_value("03 异常检测")
    at.run()
    assert not at.exception
    assert len(at.download_button) >= 1

    # Alerts page: form widgets and two exports exist.
    at.sidebar.radio[0].set_value("04 预警中心")
    at.run()
    assert not at.exception
    assert len(at.form_submit_button) == 1
    assert len(at.download_button) == 2

    # Scenario & data page: switch scenario scope to single day.
    at.sidebar.radio[0].set_value("05 情景推演与数据")
    at.run()
    assert not at.exception
    _select_by_label(at.radio, "推演时段范围").set_value("指定单日")
    at.run()
    assert not at.exception
    _select_by_label(at.selectbox, "选择推演日期")


def test_alert_workflow_form_save_reset_and_dataset_isolation(app_at):
    at = app_at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("04 预警中心")
    at.run()
    assert not at.exception

    event_id = str(_select_by_label(at.selectbox, "选择预警事件查看证据与处置").value)
    _select_by_label(at.selectbox, "处置状态").set_value("跟进中")
    _select_by_label(at.text_input, "跟进人（可选）").set_value("值班员A")
    _select_by_label(at.text_area, "巡检记录 / 处理结论（可选）").set_value(
        "现场核查为演示测试记录"
    )
    at.form_submit_button[0].click().run()
    assert not at.exception

    records = at.session_state["alert_records"]
    assert records[event_id]["status"] == "跟进中"
    assert records[event_id]["owner"] == "值班员A"
    assert any("已保存" in str(s.value) for s in at.success)

    # Reset clears edits (re-initialized records return to default status and empty owner).
    _select_by_label(at.button, "重置当前会话全部处置记录").click().run()
    assert not at.exception
    records_after_reset = at.session_state.get("alert_records", {})
    assert all(
        v.get("owner", "") == "" and v.get("status") == "待确认"
        for v in records_after_reset.values()
    )

    # Changing underlying dataset (seed) resets workflow records to prevent cross-dataset mix-ups.
    key_before = at.session_state.get("alert_dataset_key")
    _select_by_label(at.sidebar.number_input, "随机种子 seed").set_value(123)
    at.run()
    assert not at.exception
    key_after = at.session_state.get("alert_dataset_key")
    assert key_before != key_after and "|123" in str(key_after)
    assert all(
        v.get("note") != "现场核查为演示测试记录"
        for v in at.session_state.get("alert_records", {}).values()
    )


def test_external_csv_upload_strips_labels_and_never_scores_ground_truth(app_at):
    at = app_at.run()
    assert not at.exception
    _select_by_label(at.sidebar.radio, "数据来源").set_value("导入外部 CSV")
    at.run()
    assert not at.exception
    assert "不会静默回退" in _all_text_values(at)
    assert len(at.get("plotly_chart")) == 0

    raw = generate_synthetic_data("transition", days=12, seed=5).copy()
    # Adversarial file: claims synthetic truth labels on external upload.
    raw["synthetic_anomaly_flag"] = 1
    raw["synthetic_anomaly_type"] = "power_surge"
    export_cols = list(raw.columns)
    export_df = raw[export_cols]
    payload = (
        export_df.assign(
            timestamp=pd.to_datetime(export_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        )
        .to_csv(index=False)
        .encode("utf-8-sig")
    )

    at.file_uploader[0].set_value(("external_claiming_truth.csv", payload, "text/csv"))
    at.run()
    assert not at.exception
    assert EXTERNAL_BADGE in _all_text_values(at)
    assert "已剥离上传文件中的合成标签列" in _all_text_values(at)

    at.sidebar.radio[0].set_value("03 异常检测")
    at.run()
    assert not at.exception
    assert not any(m.label == "合成精确率" for m in at.metric)
    assert "内置合成数据：以下指标在预测完成后" not in _all_text_values(at)


def test_external_csv_without_breakdown_renders_gracefully(app_at):
    raw = generate_synthetic_data("summer", days=10, seed=8)
    export = exportable_source_frame(raw, include_ground_truth=False)
    export = export.drop(columns=[c for c in ENERGY_COMPONENT_COLUMNS if c in export.columns])
    payload = export.to_csv(index=False).encode("utf-8-sig")

    at = app_at.run()
    _select_by_label(at.sidebar.radio, "数据来源").set_value("导入外部 CSV")
    at.run()
    assert not at.exception
    at.file_uploader[0].set_value(("minimal_no_breakdown.csv", payload, "text/csv"))
    at.run()
    assert not at.exception

    for page in PAGE_LABELS:
        at.sidebar.radio[0].set_value(page)
        at.run()
        assert not at.exception, (
            f"Page {page} raised on no-breakdown external CSV: {[str(e.value) for e in at.exception]}"
        )


def test_external_invalid_upload_does_not_silently_fall_back(app_at):
    raw = generate_synthetic_data("winter", days=7, seed=3)
    export = exportable_source_frame(raw, include_ground_truth=False)
    export.loc[0, "energy_total_kwh"] = -25.0
    payload = to_utf8_csv_bytes(export)

    at = app_at.run()
    _select_by_label(at.sidebar.radio, "数据来源").set_value("导入外部 CSV")
    at.run()
    assert not at.exception
    at.file_uploader[0].set_value(("bad_negative.csv", payload, "text/csv"))
    at.run()
    assert not at.exception
    assert any("负值" in str(e.value) for e in at.error)
    assert "不会静默回退" in _all_text_values(at)
    assert len(at.get("plotly_chart")) == 0


def test_small_48_row_template_degrades_attribution_gracefully(app_at):
    at = app_at.run()
    _select_by_label(at.sidebar.radio, "数据来源").set_value("导入外部 CSV")
    at.run()
    assert not at.exception
    at.file_uploader[0].set_value(("sample48.csv", template_sample_csv_bytes(), "text/csv"))
    at.run()
    assert not at.exception
    assert "48" in _all_text_values(at)

    at.sidebar.radio[0].set_value("02 能耗归因")
    at.run()
    assert not at.exception
    assert any("96" in str(w.value) for w in at.warning)

    at.sidebar.radio[0].set_value("05 情景推演与数据")
    at.run()
    assert not at.exception
