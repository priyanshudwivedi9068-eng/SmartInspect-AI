"""Build the unified, leak-free YOLO dataset from verified SSGD + MSD raw annotations.

Key guarantees enforced from Phase 2 validation findings:
  1. SSGD: Ignores corrupted official COCO JSONs completely; parses ONLY raw Pascal VOC
     XML Chinese Pinyin tags (liewen->crack, huahen->scratch, baidian->white_spot,
     bengque->edge_chip, wuzi->surface_smudge; ok->empty negative background).
  2. MSD: Uses exact PASCAL VOC indexed mask values (1=oil, 2=stain, 3=scratch) instead of
     folder names, preventing cross-labeling on the 22 multi-class masks; deduplicates
     exact MD5 duplicate Scr_0075 == Scr_0159; drops <16px mask noise specks.
  3. Leakage control: Uses Union-Find grouping over:
       - SSGD 2-part ID prefixes (DDMMYY-xxxx) + pHash<=6 pairs (incl. cross-station!)
       - MSD pHash<=6 connected components (preventing same-phone train/val leakage)
     Splits groups 70% train / 15% val / 15% test stratified by source dataset.
  4. DataCluster: Strictly EXCLUDED from YOLO training/val/test due to incompatible
     whole-phone box semantics (47.1% median area vs 0.42–0.72%). Writes a clean
     298-image EXIF-verified OOD manifest under datasets/processed/ood_datacluster/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
import yaml
from PIL import Image, ImageOps

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("smartinspect.prepare")

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"

# Verified MSD indexed PNG values (from Phase 2 palette audit)
MSD_INDEX_TO_UNIFIED: dict[int, tuple[str, int]] = {
    1: ("oil", 4),      # surface_smudge
    2: ("stain", 4),    # surface_smudge
    3: ("scratch", 1),  # scratch
}


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[float, float, float, float] | None:
    x1 = max(0.0, min(float(w), x1))
    y1 = max(0.0, min(float(h), y1))
    x2 = max(0.0, min(float(w), x2))
    y2 = max(0.0, min(float(h), y2))
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1.0 or bh <= 1.0:
        return None
    return (x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h), bw / w, bh / h


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def collect_ssgd_items(ssgd_root: Path, xml_to_id: dict[str, int]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    skipped_rare_only = 0
    for station in ("lb101", "lb201"):
        folder = ssgd_root / station
        for xml_path in sorted(folder.glob("*.xml")):
            img_path = folder / f"{xml_path.stem}.jpg"
            if not img_path.exists():
                continue
            tree = ET.parse(xml_path).getroot()
            w = int(float(tree.find("size/width").text))
            h = int(float(tree.find("size/height").text))
            prefix = "-".join(xml_path.stem.split("_")[0].split("-")[:2])
            objs = tree.findall("object")
            raw_names = [o.find("name").text.strip() for o in objs]

            labels: list[tuple[int, float, float, float, float]] = []
            has_excluded_rare = False
            is_ok_only = set(raw_names) == {"ok"}
            for obj, cname in zip(objs, raw_names):
                if cname == "ok":
                    continue
                if cname not in xml_to_id:
                    has_excluded_rare = True
                    continue
                b = obj.find("bndbox")
                yolo = xyxy_to_yolo(
                    float(b.find("xmin").text),
                    float(b.find("ymin").text),
                    float(b.find("xmax").text),
                    float(b.find("ymax").text),
                    w,
                    h,
                )
                if yolo is not None:
                    labels.append((int(xml_to_id[cname]), *yolo))

            # Do NOT turn an image containing an excluded defect (pomo/louguang) into a false negative!
            if not is_ok_only and not labels and has_excluded_rare:
                skipped_rare_only += 1
                continue

            items.append(
                {
                    "uid": f"ssgd_{station}_{xml_path.stem}",
                    "source": "SSGD",
                    "subset": station,
                    "prefix_group": f"ssgd:{prefix}",
                    "image_path": img_path,
                    "width": w,
                    "height": h,
                    "labels": labels,
                    "is_negative": is_ok_only,
                }
            )
    logger.info("Collected %d SSGD items (%d rare-only images safely skipped to avoid false negatives)", len(items), skipped_rare_only)
    return items


def collect_msd_items(msd_root: Path, min_component_px: int = 16) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_md5: set[str] = set()
    dup_skipped = 0
    mapping = [
        ("oil", msd_root / "oil", msd_root / "ground_truth_2"),
        ("scratch", msd_root / "scratch", msd_root / "ground_truth_1"),
        ("stain", msd_root / "stain", msd_root / "ground_truth_1"),
    ]
    for folder_cls, img_dir, mask_dir in mapping:
        for img_path in sorted(img_dir.glob("*.jpg")):
            mask_path = mask_dir / f"{img_path.stem}.png"
            if not mask_path.exists():
                continue
            md5 = compute_md5(img_path)
            if md5 in seen_md5:
                dup_skipped += 1
                logger.info("Skipping exact MD5 duplicate MSD image: %s", img_path.name)
                continue
            seen_md5.add(md5)

            with Image.open(mask_path) as m_img:
                w, h = m_img.size
                m_arr = np.array(m_img)

            labels: list[tuple[int, float, float, float, float]] = []
            for idx_val, (_cname, cls_id) in MSD_INDEX_TO_UNIFIED.items():
                fg = (m_arr == idx_val).astype(np.uint8)
                if not fg.any():
                    continue
                n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
                for lbl in range(1, n_lbl):
                    area = int(stats[lbl, cv2.CC_STAT_AREA])
                    if area < min_component_px:
                        continue
                    x = float(stats[lbl, cv2.CC_STAT_LEFT])
                    y = float(stats[lbl, cv2.CC_STAT_TOP])
                    bw = float(stats[lbl, cv2.CC_STAT_WIDTH])
                    bh = float(stats[lbl, cv2.CC_STAT_HEIGHT])
                    yolo = xyxy_to_yolo(x, y, x + bw, y + bh, w, h)
                    if yolo is not None:
                        labels.append((cls_id, *yolo))

            items.append(
                {
                    "uid": f"msd_{folder_cls}_{img_path.stem}",
                    "source": "MSD",
                    "subset": folder_cls,
                    "prefix_group": f"msd:{folder_cls}_{img_path.stem}",
                    "image_path": img_path,
                    "width": w,
                    "height": h,
                    "labels": labels,
                    "is_negative": len(labels) == 0,
                }
            )

    for gp in sorted((msd_root / "good").glob("*.png")):
        with Image.open(gp) as im:
            w, h = im.size
        items.append(
            {
                "uid": f"msd_good_{gp.stem}",
                "source": "MSD",
                "subset": "good",
                "prefix_group": f"msd:good_{gp.stem}",
                "image_path": gp,
                "width": w,
                "height": h,
                "labels": [],
                "is_negative": True,
            }
        )
    logger.info("Collected %d MSD items (%d exact MD5 duplicate(s) removed)", len(items), dup_skipped)
    return items


def assign_phash_groups(items: list[dict[str, Any]], max_hamming: int = 6) -> None:
    """Merge group IDs using Phase 2 precomputed pHash pairs if present, else compute fresh."""
    uf = UnionFind([it["uid"] for it in items])

    # 1. Merge by prefix_group (SSGD DDMMYY-xxxx batch/device ID)
    by_prefix: dict[str, list[str]] = defaultdict(list)
    for it in items:
        by_prefix[it["prefix_group"]].append(it["uid"])
    for uids in by_prefix.values():
        for i in range(1, len(uids)):
            uf.union(uids[0], uids[i])

    # 2. Compute pHash per dataset and merge near-duplicates (hamming <= max_hamming)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_source[it["source"]].append(it)

    for source, subset in by_source.items():
        logger.info("Computing pHash clusters for %s (%d images)...", source, len(subset))
        hexes: list[str] = []
        for it in subset:
            with Image.open(it["image_path"]) as im:
                thumb = im.convert("RGB")
                thumb.thumbnail((256, 256))
                hexes.append(str(imagehash.phash(thumb)))
        bits = np.unpackbits(
            np.array([np.frombuffer(bytes.fromhex(hx), dtype=np.uint8) for hx in hexes]),
            axis=1,
        ).astype(np.uint8)
        n = len(subset)
        merged = 0
        chunk = 256
        for i in range(0, n, chunk):
            ei = min(i + chunk, n)
            diff = np.abs(bits[i:ei, None, :] - bits[None, :, :]).sum(axis=2)
            rows, cols = np.where((diff <= max_hamming) & (np.arange(n)[None, :] > np.arange(i, ei)[:, None]))
            for r_i, c_i in zip(rows.tolist(), cols.tolist()):
                uf.union(subset[i + r_i]["uid"], subset[c_i]["uid"])
                merged += 1
        logger.info("  %s: merged %d pHash<=%d near-duplicate edges", source, merged, max_hamming)

    for it in items:
        it["cluster_group"] = uf.find(it["uid"])


def stratified_group_split(
    items: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, str]:
    """Split cluster groups into train/val/test preserving source proportions."""
    rng = np.random.default_rng(seed)
    uid_to_split: dict[str, str] = {}

    # Split separately by primary source so SSGD and MSD both appear proportionally in train/val/test
    for source in ("SSGD", "MSD"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            if it["source"] == source:
                groups[it["cluster_group"]].append(it)
        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)
        # Sort roughly descending within random tie-breaking so large clusters don't skew val/test
        total = sum(len(v) for v in groups.values())
        t_target = total * train_ratio
        v_target = total * val_ratio

        counts = {"train": 0, "val": 0, "test": 0}
        # Greedy balanced fill with shuffled group order
        for gk in group_keys:
            members = groups[gk]
            sz = len(members)
            if counts["val"] + sz <= v_target or (counts["val"] < v_target and counts["train"] >= t_target):
                # Prefer val/test early? Actually fill largest deficits proportionally!
                pass
            deficits = {
                "train": t_target - counts["train"],
                "val": v_target - counts["val"],
                "test": (total - t_target - v_target) - counts["test"],
            }
            chosen = max(deficits.items(), key=lambda kv: kv[1])[0]
            counts[chosen] += sz
            for m in members:
                uid_to_split[m["uid"]] = chosen

        logger.info("%s split counts: %s (groups=%d)", source, counts, len(group_keys))
    return uid_to_split


def write_ood_manifest(dc_root: Path, out_dir: Path) -> int:
    """Validate and record the 298 clean EXIF-safe DataCluster handheld OOD images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jpgs = {p.stem: p for p in sorted(dc_root.rglob("*.jpg"))}
    xmls = {p.stem: p for p in sorted(dc_root.rglob("*.xml"))}
    manifest: list[dict[str, Any]] = []
    skipped = 0
    for stem in sorted(set(jpgs) & set(xmls)):
        img_p = jpgs[stem]
        xml_p = xmls[stem]
        try:
            with Image.open(img_p) as im:
                im = ImageOps.exif_transpose(im)
                im.load()
                tw, th = im.size
        except Exception:
            skipped += 1
            continue
        root = ET.parse(xml_p).getroot()
        objs = root.findall("object")
        if not objs:
            skipped += 1
            continue
        gt_classes = sorted({o.find("name").text.strip() for o in objs})
        manifest.append(
            {
                "stem": stem,
                "image_path": str(img_p),
                "width": tw,
                "height": th,
                "gt_classes": gt_classes,
            }
        )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote OOD DataCluster manifest: %d valid images (%d skipped corrupt/empty)", len(manifest), skipped)
    return len(manifest)


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    ssgd_root = ROOT / cfg["paths"]["raw_ssgd"]
    msd_root = ROOT / cfg["paths"]["raw_msd"]
    dc_root = ROOT / cfg["paths"]["raw_datacluster"]
    out_yolo = ROOT / cfg["paths"]["processed_yolo"]
    out_ood = ROOT / cfg["paths"]["processed_ood"]

    names: dict[int, str] = {int(k): str(v) for k, v in cfg["taxonomy"]["names"].items()}
    xml_to_id: dict[str, int] = {k: int(v) for k, v in cfg["taxonomy"]["ssgd_xml_to_id"].items()}
    min_px = int(cfg["taxonomy"].get("min_mask_component_px", 16))
    phash_thr = int(cfg["taxonomy"].get("phash_group_threshold", 6))

    ssgd_items = collect_ssgd_items(ssgd_root, xml_to_id)
    msd_items = collect_msd_items(msd_root, min_component_px=min_px)
    all_items = ssgd_items + msd_items

    assign_phash_groups(all_items, max_hamming=phash_thr)
    split_cfg = cfg["split"]
    uid_to_split = stratified_group_split(
        all_items,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        seed=int(split_cfg["seed"]),
    )

    # Clean output dirs before writing fresh split
    if out_yolo.exists():
        shutil.rmtree(out_yolo)
    for sp in ("train", "val", "test"):
        (out_yolo / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_yolo / "labels" / sp).mkdir(parents=True, exist_ok=True)

    # Verify zero group leakage across splits!
    group_splits: dict[str, set[str]] = defaultdict(set)
    manifest_rows: list[dict[str, Any]] = []
    class_counts_by_split: dict[str, Counter[str]] = {sp: Counter() for sp in ("train", "val", "test")}
    img_counts_by_split: Counter[str] = Counter()
    neg_counts_by_split: Counter[str] = Counter()

    for it in all_items:
        sp = uid_to_split[it["uid"]]
        group_splits[it["cluster_group"]].add(sp)
        ext = it["image_path"].suffix.lower()
        dst_img = out_yolo / "images" / sp / f"{it['uid']}{ext}"
        dst_lbl = out_yolo / "labels" / sp / f"{it['uid']}.txt"

        shutil.copy2(it["image_path"], dst_img)
        lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for (cid, cx, cy, bw, bh) in it["labels"]]
        dst_lbl.write_text("\n".join(lines), encoding="utf-8")

        img_counts_by_split[sp] += 1
        if it["is_negative"]:
            neg_counts_by_split[sp] += 1
        for (cid, *_rest) in it["labels"]:
            class_counts_by_split[sp][names[cid]] += 1

        manifest_rows.append(
            {
                "uid": it["uid"],
                "source": it["source"],
                "subset": it["subset"],
                "split": sp,
                "cluster_group": it["cluster_group"],
                "n_boxes": len(it["labels"]),
                "is_negative": it["is_negative"],
                "filename": dst_img.name,
            }
        )

    leaked_groups = [g for g, sps in group_splits.items() if len(sps) > 1]
    assert not leaked_groups, f"Leakage detected in groups: {leaked_groups[:5]}"

    # Write split manifest CSV
    with (out_yolo / "split_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Write YOLO data.yaml
    data_yaml = {
        "path": str(out_yolo.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(names),
        "names": names,
    }
    (out_yolo / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    # Write DataCluster handheld OOD benchmark manifest
    ood_count = write_ood_manifest(dc_root, out_ood)

    stats = {
        "total_images": len(all_items),
        "images_by_split": dict(img_counts_by_split),
        "negative_bg_images_by_split": dict(neg_counts_by_split),
        "boxes_by_split": {sp: dict(class_counts_by_split[sp]) for sp in ("train", "val", "test")},
        "total_boxes_by_class": dict(sum(class_counts_by_split.values(), Counter())),
        "unique_cluster_groups": len(group_splits),
        "leaked_groups_across_splits": len(leaked_groups),
        "ood_datacluster_valid_images": ood_count,
    }
    (out_yolo / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    # Also save a small git-tracked copy in research/!
    (ROOT / "research" / "prepared_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Prepared unified YOLO dataset cleanly! Stats:\n%s", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
