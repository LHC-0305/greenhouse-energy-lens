"""Export README static PNGs, benchmark_results.json and benchmarks.md, or verify consistency offline.

Usage:
  python scripts/export_readme_figures.py           # recompute benchmarks, write PNGs + JSON + MD
  python scripts/export_readme_figures.py --check   # fast offline verification of committed outputs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from greenhouse_lens.benchmark import run_full_benchmark  # noqa: E402
from greenhouse_lens.config import APP_NAME_ZH  # noqa: E402
from greenhouse_lens.plots import (  # noqa: E402
    fig_anomaly_performance,
    fig_attribution_decomposition,
    fig_counterfactual_scenario,
    fig_energy_overview,
)

IMG_DIR = ROOT / "docs" / "images"
JSON_PATH = ROOT / "docs" / "benchmark_results.json"
MD_PATH = ROOT / "docs" / "benchmarks.md"
README_PATH = ROOT / "README.md"


def check_existing() -> list[str]:
    """Return list of consistency problems (empty list = all consistent)."""
    problems: list[str] = []
    if not JSON_PATH.exists():
        return [
            f"缺少 {JSON_PATH.relative_to(ROOT)}，请先运行 python scripts/export_readme_figures.py"
        ]
    doc = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")
    for s in doc.get("check_strings", []):
        if s not in readme:
            problems.append(f"README 缺少基准字符串：{s[:90]}")
    for fname in doc.get("png_files", []):
        p = IMG_DIR / fname
        rel_str = f"docs/images/{fname}"
        if not p.exists() or p.stat().st_size < 10_000:
            problems.append(f"PNG 缺失或体积异常：{rel_str}")
        if rel_str not in readme:
            problems.append(f"README 未嵌入结果图：{rel_str}")
    if not MD_PATH.exists() or MD_PATH.read_text(encoding="utf-8") != doc.get("benchmarks_md", ""):
        problems.append("docs/benchmarks.md 与 benchmark_results.json 中快照不一致，请重新导出")
    return problems


def export() -> None:
    """Run deterministic benchmark, save 4 static PNGs, JSON snapshot and benchmarks.md."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    res = run_full_benchmark(days=45, seed=42, area_m2=1000.0)
    w = res["artifacts"]["winter"]
    note_common = "合成演示数据 SYNTHETIC · 非实测 · 面积 1,000 m² · 45 天（随机种子 42）"

    figs = [
        ("01_energy_overview.png", lambda: fig_energy_overview(w["df"], source_note=note_common)),
        (
            "02_attribution_decomposition.png",
            lambda: fig_attribution_decomposition(
                w["attr"],
                w["df"],
                w["holdout_pos"],
                source_note=note_common,
                scope_label=f"后 20% 留出时段（{len(w['holdout_pos'])} h）",
            ),
        ),
        (
            "03_anomaly_performance.png",
            lambda: fig_anomaly_performance(w["det"], source_note=note_common),
        ),
        (
            "04_counterfactual_scenario.png",
            lambda: fig_counterfactual_scenario(
                w["cf_hourly_first72"],
                pd.DataFrame(res["raw"]["counterfactual_minus5c"]),
                source_note=note_common,
            ),
        ),
    ]
    for fname, builder in figs:
        fig = builder()
        try:
            fig.savefig(IMG_DIR / fname, dpi=150, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"[OK] wrote docs/images/{fname} ({(IMG_DIR / fname).stat().st_size // 1024} KB)")

    payload = {
        "app": APP_NAME_ZH,
        "provenance": "synthetic_demo_only_not_field_measurement",
        "raw": res["raw"],
        "formatted": res["formatted"],
        "check_strings": res["check_strings"],
        "png_files": res["png_files"],
        "benchmarks_md": res["benchmarks_md"],
    }
    JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    MD_PATH.write_text(res["benchmarks_md"], encoding="utf-8")
    print(f"[OK] wrote {JSON_PATH.relative_to(ROOT)} and docs/benchmarks.md")

    problems = check_existing()
    if problems:
        print("[ERROR] 基准已生成，但 README 尚未同步以下字符串/图片（请先更新 README）：")
        for item in problems:
            print("  -", item)
        raise SystemExit(2)
    print("[OK] README、docs/benchmarks.md 与 benchmark_results.json 全部一致。")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for benchmark export and offline consistency verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="仅离线核验 JSON/PNG/README 一致性（秒级）"
    )
    args = parser.parse_args(argv)
    if args.check:
        problems = check_existing()
        if problems:
            for item in problems:
                print("[FAIL]", item)
            return 1
        doc = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        print(
            f"[OK] benchmark_results.json、4 张 PNG、docs/benchmarks.md 与 README 中 "
            f"{len(doc['check_strings'])} 个校验字符串完全一致。"
        )
        return 0
    export()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
