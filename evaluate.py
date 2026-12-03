"""
evaluate.py
-----------
Measures the model's TRUE accuracy (precision, recall, mAP) on a labelled
dataset and saves it to weights/eval_metrics.json, which the Statistics
page displays automatically.

Usage:
    python evaluate.py                                   # uses datasets/data.yaml, 'val' split
    python evaluate.py --data datasets/data.yaml --split test
    python evaluate.py --weights weights/best.pt --imgsz 640

Note: the per-upload "accuracy" shown for images / videos / webcam is the
model's confidence. Precision / recall / mAP need ground-truth labels, so
they are measured here on your validation/test set instead.
"""

import os
import json
import argparse
from ultralytics import YOLO


def pick_weights(explicit=None):
    if explicit:
        return explicit
    for p in (os.path.join("weights", "best.pt"),
              os.path.join("weights", "yolo11s.pt"),
              os.path.join("weights", "yolo11n.pt")):
        if os.path.exists(p):
            return p
    return "yolo11s.pt"


def main():
    ap = argparse.ArgumentParser(description="Evaluate YOLO model accuracy")
    ap.add_argument("--data", default=os.path.join("datasets", "data.yaml"))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    weights = pick_weights(args.weights)
    print(f"[evaluate] model={weights} data={args.data} split={args.split}")
    model = YOLO(weights)
    m = model.val(data=args.data, split=args.split, imgsz=args.imgsz, verbose=False)

    box = m.box
    out = {
        "model": os.path.basename(weights),
        "split": args.split,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class": {},
    }
    for i, cls_idx in enumerate(box.ap_class_index):
        name = m.names[int(cls_idx)]
        p, r, ap50, _ = box.class_result(i)
        out["per_class"][name] = {
            "precision": float(p), "recall": float(r), "map50": float(ap50)
        }

    os.makedirs("weights", exist_ok=True)
    path = os.path.join("weights", "eval_metrics.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nPrecision : {out['precision']:.3f}")
    print(f"Recall    : {out['recall']:.3f}")
    print(f"mAP@50    : {out['map50']:.3f}")
    print(f"mAP@50-95 : {out['map50_95']:.3f}")
    print(f"Saved -> {path}")


if __name__ == "__main__":
    main()
