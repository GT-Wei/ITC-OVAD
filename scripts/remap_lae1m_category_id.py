#!/usr/bin/env python3
"""
Convert the LAE-1M / LAE-80C COCO annotation files (released by LAE-DINO) to the
0-indexed category-id format used by ITC-OVAD ("*_remap.json").

Categories are sorted by their original id and renumbered 0..N-1; all annotations
are updated accordingly.

Usage:
    # one file
    python scripts/remap_lae1m_category_id.py input.json output_remap.json

    # every file used by configs/itc-ovad/dataset/lae1m.yml and eval_lae1m.yml
    python scripts/remap_lae1m_category_id.py --lae-root datasets/LAE-1M
"""
import argparse
import json
from pathlib import Path


# (input json, output json) relative to the LAE-1M root
LAE1M_FILES = [
    # LAE-FOD (training)
    ('LAE-FOD/DOTAv2/processed_LAE-1M_DOTAv2_train.json', 'LAE-FOD/DOTAv2/processed_LAE-1M_DOTAv2_train_remap.json'),
    ('LAE-FOD/DIOR/processed_LAE-1M_DIOR_train.json', 'LAE-FOD/DIOR/processed_LAE-1M_DIOR_train_remap.json'),
    ('LAE-FOD/FAIR1M/processed_LAE-1M_FAIR1M_train.json', 'LAE-FOD/FAIR1M/processed_LAE-1M_FAIR1M_train_remap.json'),
    ('LAE-FOD/NWPU-VHR-10/processed_LAE-1M_NWPU-VHR-10_train.json', 'LAE-FOD/NWPU-VHR-10/processed_LAE-1M_NWPU-VHR-10_train_remap.json'),
    ('LAE-FOD/HRSC2016/processed_LAE-1M_HRSC2016_train.json', 'LAE-FOD/HRSC2016/processed_LAE-1M_HRSC2016_train_remap.json'),
    ('LAE-FOD/RSOD/processed_LAE-1M_RSOD_train.json', 'LAE-FOD/RSOD/processed_LAE-1M_RSOD_train_remap.json'),
    ('LAE-FOD/Power-Plant/processed_LAE-1M_Power-Plant_train.json', 'LAE-FOD/Power-Plant/processed_LAE-1M_Power-Plant_train_remap.json'),
    ('LAE-FOD/xview/processed_LAE-1M_Xview_train_1024_05_modified.json', 'LAE-FOD/xview/processed_LAE-1M_Xview_train_1024_05_modified_remap.json'),
    # LAE-COD (training)
    ('LAE-COD/EMS/EMS.json', 'LAE-COD/EMS/EMS_remap.json'),
    ('LAE-COD/NWPU-RESISC45/NWPURESISC45.json', 'LAE-COD/NWPU-RESISC45/NWPURESISC45_remap.json'),
    ('LAE-COD/SLM/SLM.json', 'LAE-COD/SLM/SLM_remap.json'),
    ('LAE-COD/AID/AID.json', 'LAE-COD/AID/AID_remap.json'),
    # validation
    ('LAE-FOD/DOTAv2/DOTAv2_val.json', 'LAE-FOD/DOTAv2/DOTAv2_val_remap.json'),
    ('LAE-FOD/DIOR/DIOR_val.json', 'LAE-FOD/DIOR/DIOR_val_remap.json'),
    ('LAE-80C/LAE-80C-benchmark.json', 'LAE-80C/LAE-80C-benchmark-remap.json'),
]


def remap_category_ids(coco_data: dict) -> dict:
    categories = sorted(coco_data.get("categories", []), key=lambda x: x["id"])
    id_mapping = {}
    for new_id, cat in enumerate(categories):
        id_mapping[cat["id"]] = new_id
        cat["id"] = new_id
    coco_data["categories"] = categories

    n_unknown = 0
    for ann in coco_data.get("annotations", []):
        old = ann.get("category_id")
        if old in id_mapping:
            ann["category_id"] = id_mapping[old]
        else:
            n_unknown += 1
    if n_unknown:
        print(f"  warning: {n_unknown} annotations with unknown category_id")
    print(f"  {len(categories)} categories, {len(coco_data.get('annotations', []))} annotations")
    return coco_data


def convert(src: Path, dst: Path, indent=None):
    print(f"{src} -> {dst}")
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)
    data = remap_category_ids(data)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_json", nargs="?")
    parser.add_argument("output_json", nargs="?")
    parser.add_argument("--lae-root", type=str, default=None,
                        help="LAE-1M root: convert every annotation file used by the configs")
    parser.add_argument("--indent", type=int, default=0, help="JSON indent (0 = compact)")
    args = parser.parse_args()
    indent = args.indent if args.indent > 0 else None

    if args.lae_root:
        root = Path(args.lae_root)
        for src, dst in LAE1M_FILES:
            if not (root / src).exists():
                print(f"skip (not found): {root / src}")
                continue
            convert(root / src, root / dst, indent)
    elif args.input_json:
        src = Path(args.input_json)
        dst = Path(args.output_json) if args.output_json else src
        convert(src, dst, indent)
    else:
        parser.error("give input_json [output_json] or --lae-root")


if __name__ == "__main__":
    main()
