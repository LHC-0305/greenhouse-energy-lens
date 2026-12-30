"""Fetch or verify D-03 / D-05 non-energy pipeline sandbox files (no data bodies committed to git).

Both datasets are used strictly for pipeline sandbox validation (`energy_measured=false`, non-Shenyang climate,
`used_in_model=false`). Data bodies are downloaded by the developer from the verified public URLs below into
git-ignored `data/external/pipeline_sandbox/` and checked against locked SHA-256 checksums.

Sources & licenses (verified online 2026-12-30):
- D-03 (Koidra.AGC2022.1 in CEAOD/Data GitHub):
  URLs under https://raw.githubusercontent.com/CEAOD/Data/HEAD/GH_Lettuce/Koidra.AGC2022.1/
  Subdirectory LICENSE (MIT, Copyright 2023 Koidra Tech Inc.):
  https://github.com/CEAOD/Data/blob/main/GH_Lettuce/Koidra.AGC2022.1/LICENSE
  Original 4TU package (CC BY 4.0 per page JSON-LD): https://data.4tu.nl/datasets/21960932 (DOI 10.4121/21960932.v1)
- D-05 (East-facing South African greenhouse tunnel, Mendeley 54htxm94bv version 1):
  Dataset page: https://data.mendeley.com/datasets/54htxm94bv/1 (dataset license CC BY 4.0, NOT paper CC BY-NC-ND)
  v1 `Full Data Set.csv` file id 64b5ed0a-9cd2-4d4e-82a7-4de0a42cf4df, official SHA-256 e4051527...

Usage:
    python scripts/fetch_greenhouse_sandbox_data.py --dataset all --out-dir data/external/pipeline_sandbox
    python scripts/fetch_greenhouse_sandbox_data.py --dataset d03 --out-dir data/external/pipeline_sandbox --verify-only
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from greenhouse_lens.analytics.external_sandbox import (  # noqa: E402
    D03_EXPECTED_SHA256,
    D05_EXPECTED_SHA256,
    D05_FULL_FILENAME,
    verify_cached_d03,
    verify_cached_d05,
)

D03_RAW_BASE = "https://raw.githubusercontent.com/CEAOD/Data/HEAD/GH_Lettuce/Koidra.AGC2022.1/"
D03_URLS = {rel: D03_RAW_BASE + rel for rel in D03_EXPECTED_SHA256}

D05_DOWNLOAD_URL = (
    "https://data.mendeley.com/public-files/datasets/54htxm94bv/"
    "files/64b5ed0a-9cd2-4d4e-82a7-4de0a42cf4df/file_downloaded"
)
D05_V1_API_URL = (
    "https://data.mendeley.com/public-api/datasets/54htxm94bv/files"
    "?folder_id=root&version=1&$start=0&$limit=1000"
)


def _download_url(url: str, dest: Path) -> bytes:
    """Download URL bytes with browser UA and write atomically to destination only after non-empty check."""
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (sandbox-data-fetch/1.0)"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if len(data) < 1000:
        raise RuntimeError(f"下载内容异常偏短 ({len(data)} bytes)，拒绝写入冒充数据集: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return data


def run_fetch(dataset: str, out_dir: Path, verify_only: bool) -> None:
    """Fetch (unless verify_only) and verify D-03 and/or D-05 sandbox files; raise on any failure."""
    out_dir = Path(out_dir)
    if dataset in ("d03", "all"):
        d03_root = out_dir / "d03" / "GH_Lettuce" / "Koidra.AGC2022.1"
        if not verify_only:
            for rel, url in D03_URLS.items():
                dest = d03_root / rel
                if dest.is_file():
                    import hashlib

                    if hashlib.sha256(dest.read_bytes()).hexdigest() == D03_EXPECTED_SHA256[rel]:
                        continue
                try:
                    _download_url(url, dest)
                except Exception as exc:
                    raise RuntimeError(
                        f"[D-03 BLOCKED] 下载失败 {url}: {exc}。请检查网络后重试，严禁用合成数据顶替。"
                    ) from exc
        got = verify_cached_d03(d03_root)
        print(f"[D03_VERIFY_PASS] files={len(got)} root={d03_root}")

    if dataset in ("d05", "all"):
        d05_root = out_dir / "d05"
        csv_path = d05_root / D05_FULL_FILENAME
        if not verify_only:
            import hashlib

            need_dl = True
            if csv_path.is_file():
                need_dl = hashlib.sha256(csv_path.read_bytes()).hexdigest() != D05_EXPECTED_SHA256
            if need_dl:
                try:
                    _download_url(D05_DOWNLOAD_URL, csv_path)
                except Exception as exc:
                    raise RuntimeError(
                        f"[D-05 BLOCKED] 下载失败 {D05_DOWNLOAD_URL}: {exc}。请用浏览器打开 "
                        f"https://data.mendeley.com/datasets/54htxm94bv/1 选择 Version 1 下载 {D05_FULL_FILENAME} "
                        f"放到 {csv_path} 后用 --verify-only 核对官方 SHA-256。严禁合成顶替。"
                    ) from exc
        digest = verify_cached_d05(csv_path)
        print(f"[D05_VERIFY_PASS] sha256={digest} path={csv_path}")


def main() -> None:
    """CLI entry point for sandbox fetch and SHA-256 verification."""
    parser = argparse.ArgumentParser(
        description="Fetch/verify D-03 and D-05 pipeline sandbox data (not mirrored in git)."
    )
    parser.add_argument("--dataset", choices=["d03", "d05", "all"], default="all")
    parser.add_argument("--out-dir", default="data/external/pipeline_sandbox")
    parser.add_argument(
        "--verify-only", action="store_true", help="仅离线核对本地文件 SHA-256，不访问网络"
    )
    args = parser.parse_args()
    try:
        run_fetch(args.dataset, Path(args.out_dir), args.verify_only)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
