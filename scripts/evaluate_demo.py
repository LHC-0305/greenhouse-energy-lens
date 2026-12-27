"""Reproducible benchmark of generic detectors and Ridge attribution on synthetic presets.

Every number printed here comes from code in this repository on synthetic data only.
Run: python scripts/evaluate_demo.py
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from greenhouse_lens.analytics.anomaly import DetectorConfig, run_anomaly_detection  # noqa: E402
from greenhouse_lens.analytics.attribution import (  # noqa: E402
    ScenarioDelta,
    fit_driver_attribution,
    simulate_counterfactual,
)
from greenhouse_lens.config import ANOMALY_TYPE_LABELS, PRESET_CONFIGS  # noqa: E402
from greenhouse_lens.data.generator import generate_synthetic_data  # noqa: E402


def run_benchmark(days: int = 45, seed: int = 42) -> dict[str, object]:
    anomaly_rows: list[dict[str, object]] = []
    attribution_rows: list[dict[str, object]] = []
    counterfactual_rows: list[dict[str, object]] = []
    type_recall: dict[str, dict[str, float]] = {}

    for preset, preset_cfg in PRESET_CONFIGS.items():
        df = generate_synthetic_data(preset=preset, days=days, area_m2=1000.0, seed=seed)

        t0 = time.perf_counter()
        det = run_anomaly_detection(df, DetectorConfig(strategy="vote"))
        det_sec = time.perf_counter() - t0
        for row in det.metrics.to_dict("records"):
            anomaly_rows.append(
                {
                    "preset": preset,
                    "preset_label": str(preset_cfg["label"]),
                    "method": row["method"],
                    "method_label": row["method_label"],
                    "tp": int(row["tp"]),
                    "fp": int(row["fp"]),
                    "fn": int(row["fn"]),
                    "flagged_hours": int(row["flagged_hours"]),
                    "precision": round(float(row["precision"]), 4),
                    "recall": round(float(row["recall"]), 4),
                    "f1": round(float(row["f1"]), 4),
                    "runtime_s": round(det_sec, 3),
                }
            )
        if preset == "winter":
            tm = det.type_metrics
            for type_code in sorted(tm["type_code"].unique()):
                sub = tm[tm["type_code"] == type_code]
                type_recall[type_code] = {
                    str(r["method"]): round(float(r["recall"]), 4) for _, r in sub.iterrows()
                }
            type_recall["_labels"] = dict(ANOMALY_TYPE_LABELS)  # type: ignore[assignment]

        attr = fit_driver_attribution(df)
        m = attr.metrics
        attribution_rows.append(
            {
                "preset": preset,
                "test_r2": round(float(m["test_r2"]), 4),
                "train_r2": round(float(m["train_r2"]), 4),
                "test_mae_kwh": round(float(m["test_mae_kwh"]), 3),
                "cv_mae_mean_kwh": round(float(m["cv_mae_mean_kwh"]), 3),
                "train_rows": int(m["train_rows"]),
                "test_rows": int(m["test_rows"]),
            }
        )

        cf = simulate_counterfactual(attr, df, ScenarioDelta(outdoor_temp_delta_c=-5.0))
        counterfactual_rows.append(
            {
                "preset": preset,
                "delta_outdoor_c": -5.0,
                "delta_mean_kwh_per_hour": round(float(cf.summary["delta_mean_kwh_per_hour"]), 3),
                "ood_row_share_pct": round(float(cf.summary["ood_row_share_pct"]), 2),
            }
        )

    truth_hours = int(
        generate_synthetic_data(preset="winter", days=days, seed=seed)[
            "synthetic_anomaly_flag"
        ].sum()
    )
    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "params": {"days": days, "area_m2": 1000.0, "seed": seed, "strategy": "vote"},
        "winter_injected_anomaly_hours": truth_hours,
        "anomaly_metrics": anomaly_rows,
        "winter_type_recall": type_recall,
        "attribution_metrics": attribution_rows,
        "counterfactual_minus5c": counterfactual_rows,
    }


def to_markdown(result: dict[str, object]) -> str:
    lines = [
        "# 合成演示基准结果（可一键复现）",
        "",
        f"环境：Python {result['environment']['python']} · scikit-learn {result['environment']['scikit_learn']} · pandas {result['environment']['pandas']}",
        f"参数：days={result['params']['days']}，area_m2=1000，seed={result['params']['seed']}，融合策略 vote（至少 2 票）。",
        "",
        "> 口径声明：全部数据来自代码内简化热平衡模拟器；指标仅验证通用算法在该演示分布上的相对行为，"
        "不构成现场实测性能承诺。",
        "",
        "## 1. 异常检测（小时级，相对合成注入标签的事后评分）",
        "",
        "| 季节 | 方法 | TP | FP | FN | 标记小时 | Precision | Recall | F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in result["anomaly_metrics"]:
        lines.append(
            f"| {r['preset']} | {r['method_label']} | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{r['flagged_hours']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## 2. 驱动因素归因（时间顺序后 20% 留出集 + 训练内 5 折 TimeSeriesSplit）",
            "",
            "| 季节 | Train R² | Test R² | Test MAE (kWh) | CV MAE (kWh) | 训练/测试行数 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in result["attribution_metrics"]:
        lines.append(
            f"| {r['preset']} | {r['train_r2']:.3f} | {r['test_r2']:.3f} | {r['test_mae_kwh']:.3f} | "
            f"{r['cv_mae_mean_kwh']:.3f} | {r['train_rows']}/{r['test_rows']} |"
        )
    lines.extend(
        [
            "",
            "## 3. 情景推演方向自检（室外温度整体 -5°C，其余模型输入不变）",
            "",
            "| 季节 | 平均预测电量变化 (kWh/h) | 越出训练范围行占比 (%) |",
            "| --- | ---: | ---: |",
        ]
    )
    for r in result["counterfactual_minus5c"]:
        lines.append(
            f"| {r['preset']} | {r['delta_mean_kwh_per_hour']:+.3f} | {r['ood_row_share_pct']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行可复现合成基准并输出 Markdown / JSON")
    parser.add_argument("--days", type=int, default=45, help="每个季节的模拟天数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--json-out", type=Path, default=None, help="可选 JSON 结果输出路径")
    parser.add_argument("--md-out", type=Path, default=None, help="可选 Markdown 结果输出路径")
    args = parser.parse_args(argv)

    result = run_benchmark(days=args.days, seed=args.seed)
    md = to_markdown(result)
    print(md)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
