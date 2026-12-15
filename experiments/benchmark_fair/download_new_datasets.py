#!/usr/bin/env python
"""Fast HTTP range-request downloader for 10x Atera / Xenium public datasets.

Instead of downloading 25–70 GB full Xenium/Atera bundles (which are mostly H&E
OME-TIFF images and per-transcript parquet files), this script reads only the
ZIP Central Directory via HTTP Range requests and downloads ONLY the compact
`cell_feature_matrix.h5` (~100–400 MB) and `cells.parquet` (~15–40 MB), plus
the public 10x `*_cell_groups.csv` ground-truth annotation file.

Usage:
    micromamba run -n seededntm python experiments/benchmark_fair/download_new_datasets.py --datasets atera_BC xenium5k_OC
"""

from __future__ import annotations

import argparse
import io
import os
import struct
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
UA = "Mozilla/5.0 (X11; Linux x86_64) SeedTopic-Benchmark/1.0"

DATASETS = {
    "atera_BC": {
        "zip_url": "https://s3-us-west-2.amazonaws.com/10x.files/samples/atera/dev/WTA_Preview_FFPE_Breast_Cancer/WTA_Preview_FFPE_Breast_Cancer_outs.zip",
        "cell_groups_url": "https://cf.10xgenomics.com/samples/atera/dev/WTA_Preview_FFPE_Breast_Cancer/WTA_Preview_FFPE_Breast_Cancer_cell_groups.csv",
        "members": ["cell_feature_matrix.h5", "cells.parquet"],
    },
    "atera_CC": {
        "zip_url": "https://s3-us-west-2.amazonaws.com/10x.files/samples/atera/dev/WTA_Preview_FFPE_Cervical_Cancer/WTA_Preview_FFPE_Cervical_Cancer_xe_outs.zip",
        "cell_groups_url": "https://cf.10xgenomics.com/samples/atera/dev/WTA_Preview_FFPE_Cervical_Cancer/WTA_Preview_FFPE_Cervical_Cancer_cell_groups.csv",
        "members": ["cell_feature_matrix.h5", "cells.parquet"],
    },
    "xenium5k_OC": {
        "zip_url": "https://s3-us-west-2.amazonaws.com/10x.files/samples/xenium/3.0.0/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun_outs.zip",
        "cell_groups_url": "https://cf.10xgenomics.com/samples/xenium/3.0.0/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun_cell_groups.csv",
        "members": ["cell_feature_matrix.h5", "cells.parquet"],
        "extra_files": {
            "sc_reference_counts.h5": "https://cf.10xgenomics.com/samples/cell-exp/8.0.1/17k_Ovarian_Cancer_scFFPE/17k_Ovarian_Cancer_scFFPE_count_filtered_feature_bc_matrix.h5",
            "sc_reference_annotations.csv": "https://cf.10xgenomics.com/supp/cell-exp/FLEX_Ovarian_Barcode_Cluster_Annotation.csv",
        },
    },
    "xenium_PDAC": {
        "zip_url": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_human_Pancreas_FFPE/Xenium_V1_human_Pancreas_FFPE_outs.zip",
        "cell_groups_url": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_human_Pancreas_FFPE/Xenium_V1_human_Pancreas_FFPE_cell_groups.csv",
        "members": ["cell_feature_matrix.h5", "cells.parquet"],
    },
}


class RemoteSeekableFile(io.RawIOBase):
    """Minimal seekable file-like object backed by HTTP Range requests (supports >4GB ZIP64)."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        else:
            end = min(self.size - 1, self.pos + size - 1)
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": UA, "Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [SKIP] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"  [GET]  {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"  [OK]   {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def extract_zip_members(zip_url: str, members: list[str], out_dir: Path) -> None:
    needed = [m for m in members if not (out_dir / m).exists() or (out_dir / m).stat().st_size == 0]
    if not needed:
        print(f"  [SKIP] All target ZIP members already extracted in {out_dir}")
        return
    print(f"  [ZIP]  Opening remote ZIP directory: {zip_url}")
    rf = RemoteSeekableFile(zip_url)
    print(f"         Remote archive size: {rf.size / 1e9:.2f} GB")
    with zipfile.ZipFile(rf, "r") as zf:
        all_names = zf.namelist()
        for target in needed:
            matches = [n for n in all_names if Path(n).name == target and not n.endswith("/")]
            if not matches:
                print(f"  [WARN] Member '{target}' not found in ZIP! Available top-level: {all_names[:15]}")
                continue
            member_name = matches[0]
            info = zf.getinfo(member_name)
            dest = out_dir / target
            print(f"  [EXT]  {member_name} ({info.file_size / 1e6:.1f} MB uncompressed, compress_type={info.compress_type}) -> {dest}")
            with zf.open(info, "r") as src, open(dest, "wb") as dst:
                while True:
                    chunk = src.read(4 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
            print(f"  [OK]   {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["atera_BC", "xenium5k_OC"], choices=list(DATASETS.keys()))
    args = ap.parse_args()

    for ds in args.datasets:
        cfg = DATASETS[ds]
        out_dir = RAW_DIR / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Downloading {ds} -> {out_dir} ===")
        try:
            download_file(cfg["cell_groups_url"], out_dir / "cell_groups.csv")
        except Exception as e:
            print(f"  [WARN] cell_groups.csv download failed for {ds}: {e}")
        for fname, url in cfg.get("extra_files", {}).items():
            try:
                download_file(url, out_dir / fname)
            except Exception as e:
                print(f"  [WARN] {fname} download failed for {ds}: {e}")
        extract_zip_members(cfg["zip_url"], cfg["members"], out_dir)


if __name__ == "__main__":
    main()
