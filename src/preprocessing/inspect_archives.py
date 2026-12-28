"""Quick structural inspector for Phase 2 raw dataset archives.

Prints top-level folders, file extension counts, and sample annotation files
without modifying raw archives.
"""

from __future__ import annotations

import sys
import zipfile
from collections import Counter
from pathlib import Path


def inspect_zip(zip_path: Path, sample_limit: int = 12) -> None:
    print(f"\n{'=' * 72}")
    print(f"ARCHIVE: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)")
    if not zipfile.is_zipfile(zip_path):
        print("  [ERROR] Not a valid zip file!")
        return

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        ext_counts: Counter[str] = Counter()
        folder_counts: Counter[str] = Counter()
        samples: list[str] = []

        for info in infos:
            parts = info.filename.split("/")
            folder = "/".join(parts[: min(3, max(1, len(parts) - 1))])
            ext = Path(info.filename).suffix.lower() or "<noext>"
            ext_counts[ext] += 1
            folder_counts[folder] += 1
            if len(samples) < sample_limit:
                samples.append(info.filename)

        print(f"  Total files: {len(infos)}")
        print("  Extensions:")
        for ext, cnt in ext_counts.most_common(12):
            print(f"    {ext:<12} {cnt}")
        print("  Top folders (depth<=3):")
        for fld, cnt in sorted(folder_counts.items())[:25]:
            print(f"    {fld:<55} {cnt}")
        if len(folder_counts) > 25:
            print(f"    ... ({len(folder_counts) - 25} more folders)")
        print("  Sample paths:")
        for s in samples:
            print(f"    {s}")


def main() -> None:
    raw_dir = Path("datasets/raw")
    zips = sorted(raw_dir.rglob("*.zip"))
    if not zips:
        print("No zip archives found under datasets/raw/")
        sys.exit(1)
    for zp in zips:
        inspect_zip(zp)


if __name__ == "__main__":
    main()
