"""Generate reproducible synthetic demo data and export the data dictionary.

Examples:
    python scripts/generate_data.py --preset winter --days 45 --seed 42
    python scripts/generate_data.py --days 14 --no-anomalies --out data/generated/clean.csv
    python scripts/generate_data.py --dictionary-only --dictionary-out docs/data_dictionary.md

All generated files are synthetic demonstrations (never field measurements).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from greenhouse_lens.config import (  # noqa: E402
    APP_VERSION,
    DATA_DICTIONARY,
    ENERGY_COMPONENT_LABELS,
    GROUND_TRUTH_COLUMNS,
    PRESET_CONFIGS,
)
from greenhouse_lens.data.generator import (  # noqa: E402
    COOLING_COP,
    HEAT_PUMP_COP,
    generate_synthetic_data,
)


def build_data_dictionary_markdown() -> str:
    lines = [
        "# 数据字典（自动生成）",
        "",
        "> 本文件由 `python scripts/generate_data.py --dictionary-only --dictionary-out docs/data_dictionary.md` 生成。",
        "> 所有内置数值均为合成演示数据（`is_synthetic=True`），不代表任何真实温室实测。",
        "",
        "| 字段名 | 中文名称 | 单位 | 提供要求 | 口径说明 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in DATA_DICTIONARY:
        desc = str(item["description"]).replace("|", "\\|")
        lines.append(
            f"| `{item['column']}` | {item['name']} | {item['unit']} | {item['required']} | {desc} |"
        )
    lines.extend(
        [
            "",
            "## 模型特征白名单与边界",
            "",
            "- 合成数据始终带有 `is_synthetic=True` 与 `synthetic_anomaly_*` 事后真值标签。",
            "- 外部 CSV 导入时强制剥离 `synthetic_anomaly_*`，强制 `is_synthetic=False`，绝不把外部数据当真值合成数据评分。",
            f"- 采暖/制冷电耗采用等效电量口径：`HEAT_PUMP_COP={HEAT_PUMP_COP}`，`COOLING_COP={COOLING_COP}`（不含燃气直接燃料热耗）。",
            f"- 六个分项列：`{', '.join(ENERGY_COMPONENT_LABELS)}`。",
            "",
        ]
    )
    return "\n".join(lines)


def export_frame(df: pd.DataFrame, include_labels: bool) -> pd.DataFrame:
    allowed = [item["column"] for item in DATA_DICTIONARY]
    cols = [c for c in allowed if c in df.columns]
    if not include_labels:
        cols = [c for c in cols if c not in GROUND_TRUTH_COLUMNS]
    out = df.loc[:, cols].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="生成 Greenhouse Energy Lens 可复现合成演示数据（非实测数据）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--preset", choices=list(PRESET_CONFIGS), default="winter", help="季节预设")
    parser.add_argument("--days", type=int, default=45, help="模拟天数（7–366）")
    parser.add_argument("--area", type=float, default=1000.0, help="温室面积 m²（50–100000）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--start-date", default=None, help="可选起始日期 YYYY-MM-DD，默认按季节预设"
    )
    parser.add_argument(
        "--no-anomalies", action="store_true", help="不注入任何异常片段（纯净基线）"
    )
    parser.add_argument("--no-labels", action="store_true", help="导出 CSV 时不包含事后真值标签列")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="CSV 输出路径，默认写入 data/generated/（已被 .gitignore 忽略）",
    )
    parser.add_argument(
        "--metadata-out",
        type=Path,
        default=None,
        help="元数据 JSON 输出路径，默认为 <CSV>.meta.json",
    )
    parser.add_argument(
        "--dictionary-out",
        type=Path,
        default=None,
        help="额外导出 Markdown 格式数据字典到指定路径（不生成 CSV 时使用单独指定亦可）",
    )
    parser.add_argument(
        "--dictionary-only",
        action="store_true",
        help="仅导出数据字典，不生成时序 CSV（需配合 --dictionary-out）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dictionary_only and args.dictionary_out is None:
        parser.error("--dictionary-only 必须与 --dictionary-out PATH 一起使用")

    if args.dictionary_out is not None:
        args.dictionary_out.parent.mkdir(parents=True, exist_ok=True)
        args.dictionary_out.write_text(build_data_dictionary_markdown(), encoding="utf-8")
        print(f"已写出数据字典：{args.dictionary_out.resolve()}")

    if args.dictionary_only:
        return 0

    try:
        df = generate_synthetic_data(
            preset=args.preset,
            days=args.days,
            area_m2=args.area,
            seed=args.seed,
            start_date=args.start_date,
            inject_anomalies=not args.no_anomalies,
        )
    except ValueError as exc:
        parser.error(str(exc))

    out_path = args.out or Path("data") / "generated" / (
        f"synthetic_{args.preset}_{int(args.days)}d_area{int(args.area)}_seed{args.seed}"
        f"{'' if not args.no_anomalies else '_clean'}.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = export_frame(df, include_labels=not args.no_labels)
    csv_bytes = out_df.to_csv(index=False).encode("utf-8-sig")
    out_path.write_bytes(csv_bytes)

    sha256 = hashlib.sha256(csv_bytes).hexdigest()
    meta_path = args.metadata_out or out_path.with_suffix(out_path.suffix + ".meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    label_counts = (
        df["synthetic_anomaly_type"].value_counts().to_dict()
        if "synthetic_anomaly_type" in df
        else {}
    )
    meta = {
        "app_version": APP_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "data_source": "synthetic_demo_only_not_field_measurement",
        "preset": args.preset,
        "days": int(args.days),
        "area_m2": float(args.area),
        "seed": int(args.seed),
        "start_date": args.start_date or str(PRESET_CONFIGS[args.preset]["start_date"]),
        "inject_anomalies": not args.no_anomalies,
        "ground_truth_columns_included": not args.no_labels,
        "rows": int(len(out_df)),
        "columns": list(out_df.columns),
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "heat_pump_cop_assumption": HEAT_PUMP_COP,
        "cooling_cop_assumption": COOLING_COP,
        "csv_sha256": sha256,
        "warning": "本文件为代码合成演示数据，严禁标注为真实温室实测或用于证明第三方专有数据来源。",
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"已生成合成演示 CSV（{len(out_df)} 行，{len(out_df.columns)} 列）：{out_path.resolve()}")
    print(f"元数据 JSON：{meta_path.resolve()}")
    print(f"SHA-256：{sha256}")
    print("提示：data/generated/ 已在 .gitignore 中忽略，请勿把生成数据提交进 Git 历史。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
