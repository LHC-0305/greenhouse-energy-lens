"""导出 P3 真实公开气象（Open-Meteo 沈阳 ERA5）采暖季 HDD/CDD 节能归因实证结果、中文 PNG 并更新 README。

数据源：本地缓存 ``data/public/open_meteo_shenyang_hourly_2022_2024.json``（Open-Meteo CC BY 4.0，离线零网络）。
负荷侧为明确标注的演示物理负荷模型（注入已知 12% 保温改造），不冒充真实温室电耗。

用法：
    python scripts/export_open_meteo_case.py          # 重算并写入 JSON / PNG / README 对应区块
    python scripts/export_open_meteo_case.py --check  # 纯标准库离线核验 JSON/README/PNG/缓存SHA256（秒级）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data/public/open_meteo_shenyang_hourly_2022_2024.json"
META_PATH = ROOT / "data/public/open_meteo_shenyang_hourly_2022_2024.meta.json"
DOCS_DIR = ROOT / "docs"
IMG_DIR = DOCS_DIR / "images"
JSON_PATH = DOCS_DIR / "open_meteo_case_results.json"
README_PATH = ROOT / "README.md"
PNG_NAME = "10_open_meteo_shenyang_hdd_case.png"
PNG_PATH = IMG_DIR / PNG_NAME
START_MARK = "<!-- OPEN_METEO_CASE_SECTION_START -->"
END_MARK = "<!-- OPEN_METEO_CASE_SECTION_END -->"


def _clean(obj: Any) -> Any:
    """把 numpy 标量与数组递归转换为原生 JSON 可序列化类型。"""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [_clean(v) for v in obj.tolist()]
    return obj


def _pick_cjk_font() -> str:
    """选择可用中文字体名用于 matplotlib 局部 rc_context。"""
    from matplotlib import font_manager

    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return "DejaVu Sans"


def _render_section(res: dict[str, Any]) -> str:
    """根据计算结果字典渲染 README 中嵌入的 Markdown 区块（数字唯一事实源）。"""
    w = res["weather_facts"]
    a = res["attribution"]
    p = res["parameters"]
    lines = [
        START_MARK,
        "## 真实公开气象实证：沈阳 ERA5 采暖季节能归因（Open-Meteo + 演示负荷模型）",
        "",
        f"> **数据口径声明**：{res['data_label']}。气象来源：Open-Meteo Historical Archive API（ERA5，CC BY 4.0，"
        f"坐标 {p_lat(res)}），原始 URL、抓取时点与 SHA256 记录在 `data/public/open_meteo_shenyang_hourly_2022_2024.meta.json`，"
        "测试与 `--check` 全部离线读取本地缓存，无需联网。",
        "",
        "### 核心发现（真实结果）",
        f"- **真实采暖期气象差异**：沈阳 2022/23 采暖期（11.1–次年 3.31）HDD18 = **{w['hdd18_a_c_day']:.1f} °C·day**（均温 {w['mean_temp_a_c']:.2f} °C），"
        f"2023/24 采暖期 HDD18 = **{w['hdd18_b_c_day']:.1f} °C·day**（均温 {w['mean_temp_b_c']:.2f} °C）。"
        f"2023/24 真实冬季比上一年冷 **{w['hdd18_diff_b_minus_a_c_day']:.1f} °C·day**（采暖度日 +{w['hdd18_diff_pct']:.2f}%）。",
        f"- **注入已知改造真值（演示负荷模型）**：采暖热损失系数 `k_heat={p['k_heat_kwh_per_deg_h']} kWh/(°C·h)`，注入围护保温改造降低采暖负荷 **{p['retrofit_loss_reduction_frac'] * 100:.0f}%**。"
        f"在 B 期真实气象下理论日均节能真值 = **{a['theory_saving_kwh_per_day']:.2f} kWh/天**。",
        f"- **朴素同比的误判**：未做气象归一化的同比节能仅 **{a['naive_saving_kwh_per_day']:.2f} kWh/天**（表观节能率 {a['naive_saving_pct']:.2f}%），"
        f"绝对误差 **{a['naive_abs_error_kwh_per_day']:+.2f} kWh/天**（相对真值误差 {a['naive_rel_error_pct']:+.1f}%）——冷冬把保温节能掩盖了。",
        f"- **度日归一化的还原精度**：本仓 `run_weather_normalization`（HDD/CDD 度时 + 24 小时与周末排程 OLS）给出 **{a['norm_saving_kwh_per_day']:.2f} kWh/天**"
        f"（节能率 {a['norm_saving_pct']:.2f}%），绝对误差仅 **{a['norm_abs_error_kwh_per_day']:+.2f} kWh/天**（相对真值误差 {a['norm_rel_error_pct']:+.2f}%），"
        f"训练 R² = **{a['r2_train']:.4f}**，误差幅度较朴素同比缩小 **{a['abs_bias_reduction_factor']:.1f} 倍**。",
        f"- **桥式对账恒等式**：`Saving_naive = Saving_norm + Weather_effect` → `{a['naive_saving_kwh_per_day']:.2f} = {a['norm_saving_kwh_per_day']:.2f} + ({a['weather_effect_kwh_per_day']:.2f})`，"
        f"浮点桥式残差 = **{a['bridge_residual_kwh_per_day']:.2e} kWh/天**（< 1e-6）。",
        "",
        f"![沈阳 Open-Meteo 真实气象采暖期度日归一化实证](docs/images/{PNG_NAME})",
        "",
        "### 复现命令",
        "```bash",
        "python scripts/export_open_meteo_case.py          # 离线实跑重算 JSON / PNG / README",
        "python scripts/export_open_meteo_case.py --check  # 纯标准库秒级一致性核验",
        "```",
        END_MARK,
    ]
    return "\n".join(lines)


def p_lat(res: dict[str, Any]) -> str:
    """返回坐标字符串便于 README 展示。"""
    sm = res["source_meta"]
    return f"{sm['latitude']}°N, {sm['longitude']}°E"


def _upsert_readme_block(text: str, block: str) -> str:
    """幂等替换 README 中 OPEN_METEO_CASE 标记区块；不存在则追加到文末。"""
    if START_MARK in text and END_MARK in text:
        i = text.index(START_MARK)
        j = text.index(END_MARK) + len(END_MARK)
        return text[:i] + block + text[j:]
    return text.rstrip() + "\n\n" + block + "\n"


def _render_png(res: dict[str, Any]) -> None:
    """绘制双面板中文图：左为两采暖期真实日均温与 HDD18，右为真值/朴素同比/度日归一化对比。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    font = _pick_cjk_font()
    w = res["weather_facts"]
    a = res["attribution"]
    with matplotlib.rc_context(
        {"font.sans-serif": [font], "axes.unicode_minus": False, "figure.dpi": 130}
    ):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1]}
        )
        ta = res["daily_temperature_a_c"]
        tb = res["daily_temperature_b_c"]
        ax1.plot(
            range(1, len(ta) + 1),
            ta,
            color="#2563EB",
            lw=1.3,
            label=f"2022/23 采暖期（{w['season_a_days']:.0f} 天）",
        )
        ax1.plot(
            range(1, len(tb) + 1),
            tb,
            color="#DC2626",
            lw=1.3,
            label=f"2023/24 采暖期（{w['season_b_days']:.0f} 天）",
        )
        ax1.axhline(18.0, color="#64748B", ls="--", lw=1.0, label="采暖平衡温度 18 °C")
        ax1.set_xlabel("采暖期天数序号（11月1日起，第 d 天）")
        ax1.set_ylabel("日均室外气温（°C，真实 ERA5）")
        ax1.set_title("左：沈阳真实逐日平均气温（Open-Meteo ERA5）", fontsize=11, fontweight="bold")
        ax1.grid(alpha=0.25)
        ax1.legend(loc="lower left", fontsize=8.5)
        ax1.text(
            0.03,
            0.93,
            f"HDD18：{w['hdd18_a_c_day']:.1f} vs {w['hdd18_b_c_day']:.1f} °C·day\n"
            f"2023/24 冬季真实偏冷 +{w['hdd18_diff_b_minus_a_c_day']:.1f} °C·day",
            transform=ax1.transAxes,
            va="top",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.4", "fc": "#F8FAFC", "ec": "#CBD5E1"},
        )

        labels = ["理论真值\n(B期气象)", "朴素同比\n(未气象归一)", "度日归一化\n(本项目OLS)"]
        vals = [
            a["theory_saving_kwh_per_day"],
            a["naive_saving_kwh_per_day"],
            a["norm_saving_kwh_per_day"],
        ]
        colors = ["#64748B", "#F59E0B", "#16A34A"]
        bars = ax2.bar(labels, vals, color=colors, width=0.55, edgecolor="#334155", linewidth=0.6)
        for bar, v in zip(bars, vals, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(vals) * 0.025,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=11,
            )
        ax2.set_ylim(0, max(vals) * 1.25)
        ax2.set_ylabel("日均节能量（kWh/天）")
        ax2.set_title("右：已知 12% 保温改造节能的真值还原对比", fontsize=11, fontweight="bold")
        ax2.grid(axis="y", alpha=0.25)
        ax2.text(
            0.5,
            0.84,
            f"朴素同比误差：{a['naive_rel_error_pct']:+.1f}%（相对真值偏差）\n"
            f"度日归一化误差：{a['norm_rel_error_pct']:+.2f}%（真值 {a['theory_saving_kwh_per_day']:.2f}）\n"
            f"桥式恒等式残差 {abs(a['bridge_residual_kwh_per_day']):.1e} kWh/天",
            transform=ax2.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.45", "fc": "#FFFBEB", "ec": "#F59E0B"},
        )
        fig.suptitle(
            "公开气象实证：冷冬掩盖真实节能，度日归一化精准还原（气象=真实ERA5，负荷=演示模型）",
            fontsize=12,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PNG_PATH, dpi=130, bbox_inches="tight")
        plt.close(fig)


def compute_results() -> dict[str, Any]:
    """离线读取缓存 Open-Meteo JSON 计算实证结果。"""
    from greenhouse_lens.analytics.weather_normalization import run_open_meteo_shenyang_case

    return _clean(run_open_meteo_shenyang_case(DATA_PATH))


def _write_all() -> dict[str, Any]:
    """写入 JSON、PNG 与 README 对应区块并返回结果字典。"""
    res = compute_results()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _render_png(res)
    README_PATH.write_text(
        _upsert_readme_block(README_PATH.read_text(encoding="utf-8"), _render_section(res)),
        encoding="utf-8",
    )
    return res


def check_only() -> list[str]:
    """纯标准库离线核验：JSON 自洽、缓存 SHA256 匹配、README 数字同步、PNG 非空且含区块标记。"""
    errs: list[str] = []
    for p in (DATA_PATH, META_PATH, JSON_PATH, README_PATH, PNG_PATH):
        if not p.exists():
            errs.append(f"缺少文件：{p.relative_to(ROOT)}")
    if errs:
        return errs

    sha = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if sha != meta.get("canonical_compact_sha256"):
        errs.append(f"公开气象缓存 SHA256 不匹配：{sha} != {meta.get('canonical_compact_sha256')}")

    res = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    a = res["attribution"]
    w = res["weather_facts"]
    bridge = a["naive_saving_kwh_per_day"] - (
        a["norm_saving_kwh_per_day"] + a["weather_effect_kwh_per_day"]
    )
    if abs(bridge) > 1e-6 or abs(bridge - a["bridge_residual_kwh_per_day"]) > 1e-6:
        errs.append(f"桥式恒等式不成立或残差记录不一致：{bridge}")
    if abs((w["hdd18_b_c_day"] - w["hdd18_a_c_day"]) - w["hdd18_diff_b_minus_a_c_day"]) > 1e-6:
        errs.append("HDD18 差值不自洽")

    rm = README_PATH.read_text(encoding="utf-8")
    if START_MARK not in rm or END_MARK not in rm:
        errs.append("README 缺少 OPEN_METEO_CASE 区块标记")
        return errs
    i = rm.index(START_MARK)
    j = rm.index(END_MARK) + len(END_MARK)
    if rm[i:j] != _render_section(res):
        errs.append("README 中 OPEN_METEO_CASE 区块与 JSON 重渲染结果不一致")
    if PNG_PATH.stat().st_size < 10_000:
        errs.append(f"PNG 文件异常偏小（{PNG_PATH.stat().st_size} 字节）")
    if not math.isfinite(a["norm_saving_kwh_per_day"]):
        errs.append("节能结果非有限值")
    return errs


def main() -> int:
    """CLI 入口：默认重算并写入，`--check` 仅离线核验零写入。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="纯标准库离线一致性核验")
    args = parser.parse_args()
    if args.check:
        errs = check_only()
        if errs:
            for e in errs:
                print(f"[FAIL] {e}")
            return 1
        print(
            "[OK] P3 Open-Meteo 公开气象实证 JSON / README / PNG / 缓存SHA256 / 桥式恒等式全部一致（离线）。"
        )
        return 0
    res = _write_all()
    errs = check_only()
    if errs:
        for e in errs:
            print(f"[FAIL] 写后自检失败：{e}")
        return 1
    a = res["attribution"]
    print(
        f"[OK] 已写入 {JSON_PATH.name}、{PNG_NAME} 与 README 区块：理论真值 {a['theory_saving_kwh_per_day']:.2f}、朴素同比 {a['naive_saving_kwh_per_day']:.2f}、度日归一化 {a['norm_saving_kwh_per_day']:.2f} kWh/天。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
