"""Require exact mask RLEs for every official COCO val2017 instance."""
import argparse
import hashlib
from pathlib import Path

from pycocotools.coco import COCO as ReferenceCOCO

from ultrafast_pycocotools import COCO

INSTANCES_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances", type=Path, help="Official instances_val2017.json")
    path = parser.parse_args().instances
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != INSTANCES_SHA256:
        raise SystemExit(f"Unexpected COCO val2017 SHA-256: {digest}")

    reference, candidate = ReferenceCOCO(str(path)), COCO(path)
    if reference.anns.keys() != candidate.anns.keys():
        raise SystemExit("The annotation IDs differ from pycocotools")
    mismatches = [
        ann_id
        for ann_id, ann in reference.anns.items()
        if reference.annToRLE(ann) != candidate.annToRLE(candidate.anns[ann_id])
    ]
    if mismatches:
        raise SystemExit(f"{len(mismatches)} COCO masks differ from pycocotools: {mismatches[:20]}")
    print(f"All {len(reference.anns)} COCO masks match pycocotools.")


if __name__ == "__main__":
    main()
