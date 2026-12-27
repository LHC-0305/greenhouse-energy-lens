"""Streamlit entry point for Greenhouse Energy Lens."""

from __future__ import annotations

import hashlib
import io

import pandas as pd
import streamlit as st

from greenhouse_lens.analytics.anomaly import (
    DetectorConfig,
    RuleThresholds,
    run_anomaly_detection,
)
from greenhouse_lens.analytics.attribution import AttributionResult, fit_driver_attribution
from greenhouse_lens.config import (
    APP_NAME_ZH,
    APP_VERSION,
    FUSION_LABEL_TO_KEY,
    FUSION_STRATEGIES,
    PRESET_LABEL_TO_KEY,
)
from greenhouse_lens.data.generator import generate_synthetic_data
from greenhouse_lens.data.schema import validate_and_prepare_external_csv
from greenhouse_lens.ui.common import (
    PAGE_LABELS,
    inject_global_css,
    render_provenance_banner,
    show_df,
    template_sample_csv_bytes,
)
from greenhouse_lens.ui.context import AppContext
from greenhouse_lens.ui.views import (
    alerts_view,
    anomaly_view,
    attribution_view,
    causal_drift_view,
    overview,
    scenario_data,
)

PAGE_RENDERERS = {
    "01 运行总览": overview.render,
    "02 能耗归因": attribution_view.render,
    "03 异常检测": anomaly_view.render,
    "04 预警中心": alerts_view.render,
    "05 情景推演与数据": scenario_data.render,
    "06 因果与漂移诊断": causal_drift_view.render,
}

assert set(PAGE_RENDERERS) == set(PAGE_LABELS)


@st.cache_data(show_spinner=False)
def _cached_synthetic(preset: str, days: int, area_m2: float, seed: int) -> pd.DataFrame:
    return generate_synthetic_data(preset=preset, days=days, area_m2=area_m2, seed=seed)


@st.cache_data(show_spinner=False)
def _cached_detection(df: pd.DataFrame, config: DetectorConfig, thresholds: RuleThresholds):
    return run_anomaly_detection(df, config, thresholds)


@st.cache_data(show_spinner=False)
def _cached_attribution(
    df: pd.DataFrame, heating_balance: float, cooling_balance: float, seed: int
) -> AttributionResult:
    return fit_driver_attribution(
        df, heating_balance_temp=heating_balance, cooling_balance_temp=cooling_balance, seed=seed
    )


@st.cache_data(show_spinner=False)
def _parse_csv_bytes(file_bytes: bytes) -> tuple[pd.DataFrame, str]:
    try:
        return pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(file_bytes), encoding="gb18030"), "gb18030"


def _render_missing_or_invalid_upload(
    title: str, errors: list[str], warnings: list[str] | None = None
) -> None:
    st.title(title)
    st.warning(
        "已启用外部 CSV 数据源模式。为避免混淆数据来源，在校验通过前平台不会静默回退到合成数据。"
    )
    for err in errors:
        st.error(err)
    for warn in warnings or []:
        st.warning(warn)
    st.download_button(
        "下载 48 行 CSV 格式样例（合成演示值，可直接回传测试）",
        data=template_sample_csv_bytes(),
        file_name="csv_format_sample_48rows.csv",
        mime="text/csv",
        key="download_template_error_branch",
    )


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME_ZH} | Greenhouse Energy Lens",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_global_css()

    with st.sidebar:
        st.markdown("## 🌿 Greenhouse Energy Lens")
        st.caption(f"开源净室演示版 v{APP_VERSION} · 温室能耗归因与异常预警")
        page_label = st.radio("功能导航", PAGE_LABELS, key="nav_page")
        st.divider()

        source_label = st.radio(
            "数据来源",
            ["内置合成数据", "导入外部 CSV"],
            key="data_source_mode",
        )

        preset_key = "winter"
        days = 45
        area_m2 = 1000.0
        seed = 42
        uploaded_file = None

        if source_label == "内置合成数据":
            preset_label = st.selectbox(
                "季节与作物场景",
                list(PRESET_LABEL_TO_KEY.keys()),
                key="preset_label",
            )
            preset_key = PRESET_LABEL_TO_KEY[preset_label]
            days = int(st.slider("模拟天数", 14, 90, 45, step=1, key="sim_days"))
            area_m2 = float(
                st.number_input(
                    "温室面积 (m²)", 100, 20000, 1000, step=100, key="synthetic_area_m2"
                )
            )
            seed = int(st.number_input("随机种子 seed", 0, 99999, 42, step=1, key="synthetic_seed"))
        else:
            uploaded_file = st.file_uploader(
                "上传小时级 CSV（≤50MB）", type=["csv"], key="uploaded_csv"
            )
            area_m2 = float(
                st.number_input(
                    "温室面积 m²（用于强度与阈值缩放）",
                    50,
                    100000,
                    1000,
                    step=50,
                    key="external_area_m2",
                )
            )

        st.divider()
        with st.expander("通用口径与温度基准", expanded=False):
            carbon_factor = float(
                st.number_input(
                    "电网排放因子 kgCO₂/kWh（演示假设）",
                    0.0,
                    1.5,
                    0.55,
                    step=0.01,
                    key="carbon_factor",
                )
            )
            heating_balance = float(
                st.number_input(
                    "采暖度时基准温度 (°C)", 10.0, 22.0, 18.0, step=0.5, key="heating_balance"
                )
            )
            cooling_balance = float(
                st.number_input(
                    "制冷度时基准温度 (°C)", 18.0, 32.0, 24.0, step=0.5, key="cooling_balance"
                )
            )

        with st.expander("异常检测参数（全站共享）", expanded=False):
            fusion_label = st.selectbox(
                "融合策略", list(FUSION_STRATEGIES.values()), key="fusion_strategy"
            )
            contamination = float(
                st.slider("孤立森林污染率", 0.01, 0.15, 0.04, step=0.01, key="contamination")
            )
            z_threshold = float(
                st.slider("稳健残差 Z 阈值", 2.0, 6.0, 3.5, step=0.1, key="residual_z_threshold")
            )
            temp_dev_c = float(
                st.slider("硬规则室温偏差阈值 (°C)", 1.0, 5.0, 2.0, step=0.1, key="rule_temp_dev")
            )
            col_a, col_b = st.columns(2)
            lighting_off = float(
                col_a.number_input(
                    "离排程补光阈值\n(kW/1000m²)", 1.0, 40.0, 8.0, step=1.0, key="lighting_off_th"
                )
            )
            vent_pct = float(
                col_b.number_input(
                    "高通风阈值 (%)", 50.0, 100.0, 75.0, step=5.0, key="vent_open_th"
                )
            )
            grace_h = float(
                col_a.number_input(
                    "设定切换缓冲 (h)", 0.0, 6.0, 2.0, step=0.5, key="setpoint_grace_th"
                )
            )

        st.divider()
        st.caption(
            "开源边界：仅用代码合成数据与通用公开算法；不含任何第三方专有核心、内部参数、"
            "第三方私有实测数据，也不连接现场控制器。"
        )

    if heating_balance >= cooling_balance:
        st.error("采暖度时基准温度必须低于制冷度时基准温度，请调整左侧「通用口径与温度基准」。")
        st.stop()

    import_report_dict = None
    upload_meta: dict[str, object] = {}

    if source_label == "内置合成数据":
        raw_source = _cached_synthetic(preset_key, days, area_m2, seed)
        source_kind = "synthetic"
        source_note = f"合成演示数据 SYNTHETIC · 非实测 · {preset_key} · seed={seed}"
        dataset_key = f"synthetic|{preset_key}|{days}|{area_m2:.0f}|{seed}"
        upload_meta.update({"preset": preset_key, "seed": seed, "area_m2": area_m2})
    else:
        if uploaded_file is None:
            _render_missing_or_invalid_upload(
                "外部 CSV 导入", ["尚未选择 CSV 文件，请上传或先下载下方样例。"]
            )
            st.stop()
        file_bytes = uploaded_file.getvalue()
        sha256 = hashlib.sha256(file_bytes).hexdigest()
        try:
            raw_upload, encoding_used = _parse_csv_bytes(file_bytes)
        except Exception as exc:
            _render_missing_or_invalid_upload(
                "外部 CSV 解析失败", [f"CSV 解析异常：{type(exc).__name__}: {exc}"]
            )
            st.stop()
        clean_df, report = validate_and_prepare_external_csv(raw_upload)
        report.warnings.insert(0, f"文件编码识别为 {encoding_used}；原始 SHA-256={sha256[:16]}…")
        import_report_dict = report.to_dict()
        upload_meta = {
            "filename": uploaded_file.name,
            "bytes": len(file_bytes),
            "sha256": sha256,
            "encoding": encoding_used,
        }
        if not report.ok or clean_df is None:
            _render_missing_or_invalid_upload(
                "外部 CSV 未通过数据校验", report.errors, report.warnings
            )
            st.stop()
        if len(clean_df) < 24:
            _render_missing_or_invalid_upload(
                "外部 CSV 有效数据不足",
                [f"清洗后仅剩 {len(clean_df)} 行；异常检测至少需要 24 行逐小时数据。"],
                report.warnings,
            )
            st.stop()
        raw_source = clean_df
        source_kind = "external"
        source_note = f"外部导入 CSV · 来源由导入者声明 · sha256={sha256[:10]}"
        dataset_key = f"external|{sha256}"

    # Reset only the display-range widget when dataset date bounds change.
    min_date = pd.to_datetime(raw_source["timestamp"]).min().normalize().date()
    max_date = pd.to_datetime(raw_source["timestamp"]).max().normalize().date()
    bounds = (str(min_date), str(max_date))
    if st.session_state.get("date_span_bounds") != bounds:
        st.session_state.pop("analysis_date_range", None)
        st.session_state["date_span_bounds"] = bounds

    with st.sidebar:
        st.divider()
        st.caption("展示时段筛选（模型在全量数据上拟合，图表与事件列表按此时段过滤）")
        chosen_range = st.date_input(
            "展示日期范围",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="analysis_date_range",
        )

    range_seq = list(chosen_range) if isinstance(chosen_range, (tuple, list)) else [chosen_range]
    start_date = pd.Timestamp(range_seq[0]).normalize()
    end_date = pd.Timestamp(range_seq[-1]).normalize() + pd.Timedelta(days=1)
    if end_date <= start_date:
        end_date = start_date + pd.Timedelta(days=1)

    config = DetectorConfig(
        strategy=FUSION_LABEL_TO_KEY[fusion_label],
        contamination=contamination,
        residual_z_threshold=z_threshold,
        heating_balance_temp=heating_balance,
        cooling_balance_temp=cooling_balance,
        area_m2=area_m2,
        random_state=int(upload_meta.get("seed", 42)) if source_kind == "synthetic" else 42,
    )
    thresholds = RuleThresholds(
        lighting_off_kw_per_1000m2=lighting_off,
        vent_open_pct=vent_pct,
        temp_deviation_c=temp_dev_c,
        setpoint_grace_hours=grace_h,
    )

    with st.spinner("正在运行通用基线模型与异常检测…"):
        detection = _cached_detection(raw_source, config, thresholds)
        attribution = (
            _cached_attribution(raw_source, heating_balance, cooling_balance, config.random_state)
            if len(raw_source) >= 96
            else None
        )

    # Never mix workflow records across different underlying datasets.
    if st.session_state.get("alert_dataset_key") != dataset_key:
        st.session_state["alert_dataset_key"] = dataset_key
        st.session_state["alert_records"] = {}
        st.session_state.pop("alert_selected_id", None)

    ctx = AppContext(
        source_kind=source_kind,
        source_note=source_note,
        dataset_key=dataset_key,
        area_m2=area_m2,
        carbon_factor=carbon_factor,
        analysis_start=start_date,
        analysis_end_exclusive=end_date,
        source_raw=raw_source,
        detection=detection,
        attribution=attribution,
        import_report=import_report_dict,
        upload_meta=upload_meta,
    )

    render_provenance_banner(ctx)
    if import_report_dict and import_report_dict.get("warnings"):
        with st.expander(
            f"外部 CSV 导入报告：校验通过（{len(import_report_dict['warnings'])} 条提示）"
        ):
            for warning in import_report_dict["warnings"]:
                st.caption(f"• {warning}")
            stats_df = pd.DataFrame(
                [{"项目": str(k), "数值": str(v)} for k, v in import_report_dict["stats"].items()]
            )
            show_df(stats_df)

    PAGE_RENDERERS[page_label](ctx)


if __name__ == "__main__":
    main()
