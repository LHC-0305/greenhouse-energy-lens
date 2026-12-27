"""Shared UI helpers, safe HTML banners and CSV serialization."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from greenhouse_lens.config import (
    DATA_DICTIONARY,
    EXTERNAL_BADGE,
    GROUND_TRUTH_COLUMNS,
    SYNTHETIC_BADGE,
)
from greenhouse_lens.data.generator import generate_synthetic_data

PAGE_LABELS: list[str] = [
    "01 运行总览",
    "02 能耗归因",
    "03 异常检测",
    "04 预警中心",
    "05 情景推演与数据",
    "06 因果与漂移诊断",
]

CUSTOM_CSS = """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1440px;}
.gel-hero {padding: 14px 18px; border-radius: 12px; background: linear-gradient(135deg, #0F766E 0%, #115E59 100%); color: #FFFFFF; margin-bottom: 14px;}
.gel-hero h2 {margin: 0 0 4px 0; font-size: 1.35rem; color: #FFFFFF;}
.gel-hero p {margin: 0; font-size: 0.88rem; color: #CCFBF1;}
.gel-banner {padding: 10px 14px; border-radius: 10px; margin: 4px 0 16px 0; font-size: 0.9rem; line-height: 1.55;}
.gel-banner-syn {background: #ECFDF5; border-left: 5px solid #0F766E; color: #134E4A;}
.gel-banner-ext {background: #FFFBEB; border-left: 5px solid #D97706; color: #78350F;}
.gel-card {padding: 14px 16px; border-radius: 12px; background: #FFFFFF; border: 1px solid #E2E8F0; margin-bottom: 10px;}
.gel-card h4 {margin: 0 0 6px 0; color: #0F766E; font-size: 1rem;}
.gel-card p {margin: 0; color: #334155; font-size: 0.88rem; line-height: 1.6;}
</style>
"""


def inject_global_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="gel-hero"><h2>{html.escape(title)}</h2><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def render_provenance_banner(ctx: Any) -> None:
    start = ctx.analysis_start.strftime("%Y-%m-%d")
    end = (ctx.analysis_end_exclusive - pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
    if ctx.source_kind == "synthetic":
        badge = SYNTHETIC_BADGE
        css_class = "gel-banner gel-banner-syn"
        detail = "由代码内物理启发简化方程生成；真值标签只用于事后评分，绝不进入模型。"
    else:
        badge = EXTERNAL_BADGE
        css_class = "gel-banner gel-banner-ext"
        detail = "上传文件中的标签列已被剥离；平台不对其是否实测或是否涉密作保证，请勿上传第三方受限数据。"
    st.markdown(
        f'<div class="{css_class}"><strong>{html.escape(badge)}</strong>'
        f" ｜ 当前展示时段：{html.escape(start)} 至 {html.escape(end)}（共 {len(ctx.display_df):,} 行）"
        f" ｜ {html.escape(detail)}</div>",
        unsafe_allow_html=True,
    )


def render_info_card(title: str, body: str) -> None:
    st.markdown(
        f'<div class="gel-card"><h4>{html.escape(title)}</h4><p>{html.escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def render_talking_points(points: list[str]) -> None:
    with st.expander("💡 方法要点与口径说明（结论均来自实跑结果）"):
        for point in points:
            st.markdown(f"- {point}")


def show_chart(fig: Any, key: str | None = None) -> None:
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        key=key,
        config={
            "displaylogo": False,
            "responsive": True,
            "toImageButtonOptions": {"format": "png", "scale": 2},
        },
    )


def show_df(data: pd.DataFrame, **kwargs: Any) -> None:
    kwargs.setdefault("hide_index", True)
    st.dataframe(data, width="stretch", **kwargs)


CSV_FORMULA_PREFIXES = ("=", "+", "-", "@")


def _escape_csv_formula_cell(value: Any) -> Any:
    if isinstance(value, str) and value.lstrip().startswith(CSV_FORMULA_PREFIXES):
        return "'" + value
    return value


def to_utf8_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize to UTF-8-sig CSV, neutralizing spreadsheet formula triggers in text cells.

    Numeric columns (including negative numeric values) are never modified.
    """
    safe_df = df.copy()
    for col in safe_df.columns:
        dtype = safe_df[col].dtype
        if isinstance(dtype, pd.StringDtype) or pd.api.types.is_object_dtype(dtype):
            safe_df[col] = safe_df[col].map(_escape_csv_formula_cell)
    return safe_df.to_csv(index=False).encode("utf-8-sig")


def exportable_source_frame(df: pd.DataFrame, include_ground_truth: bool) -> pd.DataFrame:
    """Export raw/standard schema columns only (derived helpers omitted)."""
    columns = [item["column"] for item in DATA_DICTIONARY if item["column"] in df.columns]
    columns = [
        c
        for c in columns
        if c != "is_synthetic" and (include_ground_truth or c not in GROUND_TRUTH_COLUMNS)
    ]
    out = df.loc[:, columns].copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out["is_synthetic"] = bool(include_ground_truth)
    return out


def template_sample_csv_bytes() -> bytes:
    """48-row, clearly synthetic format sample that can be uploaded back directly."""
    sample = generate_synthetic_data(
        preset="winter", days=7, area_m2=1000.0, seed=7, inject_anomalies=False
    ).iloc[:48]
    export_cols = [
        item["column"]
        for item in DATA_DICTIONARY
        if item["column"] in sample.columns and item["column"] not in GROUND_TRUTH_COLUMNS
    ]
    out = sample.loc[:, export_cols].copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["is_synthetic"] = False
    return to_utf8_csv_bytes(out)


def data_dictionary_frame() -> pd.DataFrame:
    """Formatted data dictionary table."""
    df = pd.DataFrame(DATA_DICTIONARY)
    return df.rename(
        columns={
            "column": "字段名",
            "name": "中文名称",
            "unit": "单位",
            "required": "提供要求",
            "description": "口径说明",
        }
    )
