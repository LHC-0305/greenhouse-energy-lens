"""Core export helpers: safe CSV/Excel, Chinese font setup and self-contained HTML reports.

Pure Python / pandas / matplotlib module with zero Streamlit dependency so results can be
reused in CLI scripts, examples and unit tests, and wired into the UI as thin wrappers.
"""

from __future__ import annotations

import base64
import html
import io
import re
from typing import Any

import matplotlib

matplotlib.use("Agg", force=False)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

FORMULA_PREFIXES = ("=", "+", "-", "@")
ILLEGAL_SHEET_CHARS = re.compile(r"[\[\]:*?/\\]")

CJK_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "PingFang SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]


def setup_cjk_font() -> str:
    """Configure matplotlib rcParams for Chinese labels and return the resolved font name.

    Picks the first installed CJK-capable font from ``CJK_FONT_CANDIDATES`` (Windows Microsoft YaHei /
    SimHei, Linux Noto Sans CJK SC, macOS PingFang SC) and disables unicode-minus glyph fallback
    issues. Safe to call repeatedly and idempotent.
    """
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in CJK_FONT_CANDIDATES if name in installed), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen, *CJK_FONT_CANDIDATES]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    return chosen


def escape_spreadsheet_cell(value: Any) -> Any:
    """Prefix strings starting with formula trigger characters with a single quote."""
    if isinstance(value, str) and value.lstrip().startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def sanitize_dataframe_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with text cells escaped against spreadsheet formula injection."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or isinstance(out[col].dtype, pd.StringDtype):
            out[col] = out[col].map(escape_spreadsheet_cell)
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8-sig CSV bytes (Excel friendly) with formula protection."""
    safe = df.copy()
    for col in safe.columns:
        if safe[col].dtype == object or isinstance(safe[col].dtype, pd.StringDtype):
            safe[col] = safe[col].map(escape_spreadsheet_cell)
    return safe.to_csv(index=False).encode("utf-8-sig")


def safe_sheet_name(name: str, existing: set[str]) -> str:
    """Build a unique Excel sheet name of at most 31 chars without reserved characters."""
    base = ILLEGAL_SHEET_CHARS.sub("-", str(name)).strip("' ")[:31] or "Sheet"
    candidate = base
    seq = 2
    while candidate in existing:
        suffix = f"_{seq}"
        candidate = base[: 31 - len(suffix)] + suffix
        seq += 1
    existing.add(candidate)
    return candidate


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Serialize multiple DataFrames into an .xlsx workbook (bytes in memory).

    Includes formula-injection escaping, safe unique sheet names (<=31 chars), frozen header row,
    bold header font and sensible initial column widths.
    """
    if not sheets:
        raise ValueError("至少提供一个工作表才能导出 Excel。")
    buf = io.BytesIO()
    used: set[str] = set()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for raw_name, frame in sheets.items():
            name = safe_sheet_name(raw_name, used)
            frame_safe = sanitize_dataframe_for_excel(frame)
            frame_safe.to_excel(writer, sheet_name=name, index=False)
            ws = writer.book[name]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
            for idx, col in enumerate(frame_safe.columns, start=1):
                sample_widths = [
                    3 if pd.isna(v) else min(len(str(v)), 40)
                    for v in frame_safe[col].head(200).tolist()
                ]
                width = max([len(str(col)) * 2] + sample_widths) + 3
                ws.column_dimensions[get_column_letter(idx)].width = min(max(width, 10), 46)
    return buf.getvalue()


def figure_to_base64_png(fig: Any, dpi: int = 125) -> str:
    """Render a matplotlib figure to a base64 PNG string (caller remains owner of closing it)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _format_html_cell(value: Any) -> str:
    if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (pd.Timestamp,)):
        return html.escape(value.strftime("%Y-%m-%d %H:%M:%S"))
    if isinstance(value, (float, np.floating)):
        return html.escape(f"{float(value):.4f}")
    return html.escape(str(value))


def dataframe_to_html_table(df: pd.DataFrame, max_rows: int = 60) -> str:
    """Render a DataFrame as a pure escaped HTML table (missing values shown as em-dash)."""
    sub = df.head(max_rows)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in sub.columns)
    body_rows = []
    for _, row in sub.iterrows():
        body_rows.append(
            "<tr>" + "".join(f"<td>{_format_html_cell(v)}</td>" for v in row) + "</tr>"
        )
    note = ""
    if len(df) > max_rows:
        note = f"<p class='muted'>仅展示前 {max_rows} 行（共 {len(df)} 行），完整数据请下载 CSV/Excel。</p>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>{note}"


def html_report_bytes(
    title: str,
    subtitle: str,
    kpis: list[tuple[str, str]],
    figures: list[tuple[str, Any]],
    tables: list[tuple[str, pd.DataFrame]],
    notes: list[str],
) -> bytes:
    """Build a deterministic, self-contained offline HTML report (bytes).

    All user-controlled text is HTML-escaped, figures are embedded as base64 PNG images, no external
    scripts/stylesheets or network links are referenced, and no wall-clock timestamp is embedded so
    identical inputs produce byte-identical outputs.
    """
    css = (
        "body{font-family:'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif;"
        "margin:24px;color:#0f172a;background:#f8fafc;line-height:1.6;}"
        ".card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px;margin:14px 0;}"
        "h1{margin-top:0;color:#0f766e;font-size:24px;}h2{color:#0f766e;font-size:18px;margin-top:0;}"
        ".kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;}"
        ".kpi{background:#ecfdf5;border:1px solid #99f6e4;border-radius:8px;padding:12px;}"
        ".kpi .v{font-size:22px;font-weight:700;color:#0f766e;}.kpi .l{font-size:12px;color:#475569;}"
        "table{border-collapse:collapse;width:100%;font-size:12px;background:#fff;}"
        "th,td{border:1px solid #e2e8f0;padding:6px 8px;text-align:left;}"
        "th{background:#f1f5f9;}img{max-width:100%;height:auto;border:1px solid #e2e8f0;border-radius:6px;}"
        ".banner{background:#fffbeb;border:1px solid #fbbf24;color:#92400e;padding:12px;border-radius:8px;}"
        ".muted{color:#64748b;font-size:12px;}ul{padding-left:20px;}"
    )
    parts = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        f"<style>{css}</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
        f"<p class='muted'>{html.escape(subtitle)}</p>",
        "<div class='banner'><strong>口径声明：</strong>本报告默认基于内置合成演示数据（非现场实测），"
        "异常评分为相对合成注入标签的事后评分，不代表现场性能承诺；导出前请在平台核对来源横幅。</div>",
        "<div class='card kpis'>",
    ]
    for label, val in kpis:
        parts.append(
            f"<div class='kpi'><div class='l'>{html.escape(str(label))}</div>"
            f"<div class='v'>{html.escape(str(val))}</div></div>"
        )
    parts.append("</div>")
    for cap, fig in figures:
        b64 = figure_to_base64_png(fig)
        parts.append(
            f"<div class='card'><h2>{html.escape(cap)}</h2>"
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(cap)}"></div>'
        )
    for tname, tdf in tables:
        parts.append(
            f"<div class='card'><h2>{html.escape(tname)}</h2>{dataframe_to_html_table(tdf)}</div>"
        )
    parts.append("<div class='card'><h2>方法、口径与边界说明</h2><ul>")
    for note in notes:
        parts.append(f"<li>{html.escape(str(note))}</li>")
    parts.append("</ul></div></body></html>")
    return "".join(parts).encode("utf-8")


def build_detection_detail_frame(detection_df: pd.DataFrame) -> pd.DataFrame:
    """Select model output columns for CSV export — never includes ground-truth label columns."""
    cols = [
        ("timestamp", "时间"),
        ("energy_total_kwh", "实际电量_kWh"),
        ("expected_energy_kwh", "期望基线电量_kWh"),
        ("residual_kwh", "残差_kWh"),
        ("rule_flag", "规则检出"),
        ("residual_flag", "稳健残差检出"),
        ("isolation_flag", "孤立森林检出"),
        ("vote_count", "票数_0到3"),
        ("anomaly_flag", "融合检出"),
        ("anomaly_score", "融合异常分数"),
    ]
    present = [(c, zh) for c, zh in cols if c in detection_df.columns]
    out = detection_df[[c for c, _ in present]].copy()
    out.columns = [zh for _, zh in present]
    out["时间"] = pd.to_datetime(out["时间"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    return out


def build_summary_sheets(
    kpi_dict: dict[str, Any],
    end_use_df: pd.DataFrame | None,
    det_metrics_df: pd.DataFrame,
    attr_metrics: dict[str, Any] | None,
    perm_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
    meta_rows: list[tuple[str, str]],
    dict_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Assemble summary Excel sheets (small aggregated tables, zero ground-truth leakage)."""
    kpi_cn = {
        "total_energy_kwh": "总电量 (kWh)",
        "mean_hourly_kwh": "时段平均功率 (kW/kWh·h⁻¹)",
        "peak_hourly_kwh": "峰值时段电量 (kWh)",
        "energy_intensity_kwh_m2": "单位面积能耗强度 (kWh/m²)",
        "carbon_tonnes_estimate": "估算间接碳排放 (tCO₂，演示因子)",
        "comfort_share_pct": "室温在目标±舒适带内时间占比 (%)",
        "hours": "统计小时数 (h)",
        "anomaly_hours": "融合标记小时数 (h)",
        "anomaly_hour_share_pct": "融合标记小时占比 (%)",
        "estimated_excess_kwh": "标记时段超额电量估计 (kWh)",
    }
    kpi_rows = [{"指标": kpi_cn.get(k, k), "数值": v} for k, v in kpi_dict.items() if v is not None]
    sheets: dict[str, pd.DataFrame] = {"核心KPI": pd.DataFrame(kpi_rows)}
    if end_use_df is not None:
        sheets["分项能耗结构"] = end_use_df.rename(
            columns={
                "label": "分项名称",
                "total_kwh": "时段累计电量_kWh",
                "share_pct": "占比_pct",
                "mean_kwh": "小时均值_kWh",
                "peak_kwh": "小时峰值_kWh",
                "corr_outdoor_temp": "与室外温度相关系数",
            }
        ).drop(columns=["component"], errors="ignore")
    sheets["异常检测指标"] = det_metrics_df
    if attr_metrics is not None:
        sheets["归因模型指标"] = pd.DataFrame(
            [{"指标": k, "数值": v} for k, v in attr_metrics.items()]
        )
    if perm_df is not None:
        sheets["组别置换重要性"] = perm_df.rename(
            columns={
                "group": "驱动因素组",
                "importance_mean_kwh": "打乱后MAE增量均值_kWh",
                "importance_std_kwh": "增量标准差_kWh",
                "baseline_mae_kwh": "测试集基准MAE_kWh",
            }
        )
    if events_df is not None and not events_df.empty:
        export_ev = events_df.drop(columns=["start_pos", "end_pos"], errors="ignore").copy()
        sheets["预警事件清单"] = export_ev
    meta_df = pd.DataFrame([{"项目": k, "说明": v} for k, v in meta_rows])
    sheets["口径与来源说明"] = meta_df
    if dict_df is not None and not dict_df.empty:
        sheets["数据字典"] = dict_df
    return sheets
