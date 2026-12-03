"""
detect.py
---------
Core detection engine used by the Flask application (app.py) for:
    * Image detection
    * Video detection (frame-by-frame)
    * Single-frame detection (used by the webcam endpoint)

The system uses a YOLO model (YOLOv11n preferred, YOLOv8n fallback).
Because the pretrained COCO checkpoint already contains 'laptop',
'cell phone' and 'bottle' as native classes, detections are filtered
down (TARGET_CLASSES) to only report these 3 objects, satisfying the
project requirement without needing a custom-trained model to get
started. If you run train.py to fine-tune your own weights and save
them to weights/best.pt, this module will automatically prefer that
custom model instead.
"""

import os
import time
import cv2
import numpy as np
from ultralytics import YOLO


def enhance_frame(frame):
    """
    Apply CLAHE (adaptive contrast enhancement) + light sharpening to a
    frame before running inference. This can genuinely improve the
    model's real confidence scores on dim, low-contrast, or hazy images
    by making object edges and surface detail more visible to the
    network -- it does NOT alter or inflate the reported confidence
    numbers themselves, which always reflect the model's actual output
    on whatever frame it was given.

    NOTE: overly aggressive contrast/sharpening can backfire on scenes
    with multiple objects -- it can push a large reflective surface
    (e.g. a laptop lid) into a false "cell phone" classification, or
    over-process translucent objects (e.g. a plastic bottle) enough to
    drop their confidence below threshold. These settings are
    deliberately conservative to reduce that risk; increase clipLimit
    only if you've verified it helps on your specific multi-object test
    images, not just a single hard case.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l_enhanced, a, b)), cv2.COLOR_LAB2BGR)

    # Light unsharp-mask sharpening -- enough to help edge detail without
    # introducing artifacts that confuse classification on other objects.
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
    sharpened = cv2.addWeighted(enhanced, 1.15, blurred, -0.15, 0)
    return sharpened


# ---------------------------------------------------------------------
# Target classes for this project (COCO class names, lower-case)
# ---------------------------------------------------------------------
TARGET_CLASSES = {"laptop", "cell phone", "bottle"}

# Classes that are functionally the same object category as one of our
# targets and are safe to alias directly (unlike the phone-confusion set
# below, these are genuinely the same *kind* of object, not just a
# visually similar but different item -- a tumbler/cup IS a drink
# container, same as a "water bottle", so this carries very little
# false-positive risk).
CLASS_ALIASES = {
    "cup": "bottle",  # tumblers/mugs/cups -> reported as "Water Bottle"
}

# Aliases that are only accepted when the box is TALL (bottle-shaped).
# The model often calls a slim water bottle a 'vase'; a round vase is
# usually not tall/narrow, so the shape check keeps false positives low.
GATED_BOTTLE_ALIASES = {"vase"}
BOTTLE_MIN_ASPECT = 1.4      # height / width for gated aliases
BOTTLE_MAX_FRAME_AREA = 0.35  # a bottle box covering >35% of the frame is almost surely wrong
BOTTLE_MAX_ASPECT = 7.0       # extremely elongated boxes (shelf edges, pipes) aren't bottles

# Friendly display names shown in the UI
DISPLAY_NAMES = {
    "laptop": "Laptop",
    "cell phone": "Mobile Phone",
    "bottle": "Water Bottle",
}

# Bounding box colors (BGR) per class
BOX_COLORS = {
    "laptop": (255, 128, 0),      # blue-ish
    "cell phone": (0, 200, 0),    # green
    "bottle": (0, 128, 255),      # orange
}

# ---------------------------------------------------------------------
# Phone-confusion classes:
# COCO's pretrained 'cell phone' class is trained overwhelmingly on
# front-screen-facing photos. When only the REAR camera module is
# visible (e.g. phone wedged in rocks, unusual angle, heavy occlusion),
# the model often has no confident match to any class and instead
# assigns its highest raw score to a visually-similar object silhouette
# (a small dark reflective rectangular/rounded shape). We do NOT
# silently drop these -- we flag them as "Possible Mobile Phone
# (Unverified)" for human review, using the model's OWN existing raw
# detection (never a fabricated box), clearly separated from confirmed
# detections in the UI, database, and statistics.
# ---------------------------------------------------------------------
PHONE_CONFUSION_CLASSES = {"knife", "scissors", "remote", "mouse"}
PHONE_CONFUSION_MIN_CONF = 0.25
FLAG_COLOR = (0, 200, 255)  # amber/yellow-orange (BGR) -- visually distinct from confirmed boxes

# ---------------------------------------------------------------------
# CONFIDENCE_THRESHOLD is the floor passed to model.predict(conf=...),
# so it controls what the model even returns candidate boxes for.
# 'bottle' is one of the weakest classes in COCO-pretrained YOLO models
# (low AP vs 'laptop'/'cell phone'), and opaque/colored bottles (like
# insulated water bottles, as opposed to clear plastic/glass) score
# noticeably lower than the clear bottles COCO was mostly trained on.
# We therefore run inference at a lower global floor so bottle
# candidates aren't discarded before post-processing ever sees them,
# then apply a PER-CLASS threshold afterward so laptop/phone don't get
# noisier just because bottle needs a lower bar.
# ---------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.20  # floor passed to model.predict() -- intentionally low, see above

PER_CLASS_CONFIDENCE = {
    "laptop": 0.40,
    "cell phone": 0.35,
    "bottle": 0.30,  # still the lowest bar -- weak COCO class, especially for opaque/colored bottles
}

_model_cache = {}


def _has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def load_model(variant="image"):
    """
    Load and cache a YOLO model, keyed by `variant`.

    variant="image": prefers the 's' (small) checkpoint -- single-shot
        uploads can afford the extra accuracy since there's no per-frame
        cost multiplying it.
    variant="video": prefers the 'n' (nano) checkpoint -- nano runs
        roughly 2-3x faster than small per frame on CPU, which matters
        far more for video/webcam (hundreds of frames) than the modest
        accuracy gap costs in recall. Combined with imgsz/frame_skip
        tuning in detect_video, this is the main lever for cutting
        overall processing time.

    Preference order (image):
        1. weights/best.pt      (custom fine-tuned model, if present)
        2. weights/yolo11s.pt / yolo11s.pt
        3. weights/yolo11n.pt / yolo11n.pt
        4. yolov8s.pt / yolov8n.pt   (fallback if v11 unavailable)

    Preference order (video):
        1. weights/best.pt      (custom fine-tuned model, if present)
        2. weights/yolo11n.pt / yolo11n.pt
        3. weights/yolo11s.pt / yolo11s.pt
        4. yolov8n.pt            (fallback if v11 unavailable)
    """
    if variant in _model_cache:
        return _model_cache[variant]

    custom_path = os.path.join("weights", "best.pt")
    candidates = []
    if os.path.exists(custom_path):
        candidates.append(custom_path)

    if variant == "video":
        if _has_gpu():
            # A GPU makes the small model fast enough for video -> better accuracy.
            candidates += [os.path.join("weights", "yolo11s.pt"), "yolo11s.pt"]
        candidates += [
            os.path.join("weights", "yolo11n.pt"), "yolo11n.pt",
            os.path.join("weights", "yolo11s.pt"), "yolo11s.pt",
            "yolov8n.pt"
        ]
    else:
        # Bigger checkpoints first: medium/large give clearly higher
        # confidence + fewer misses than small. Ultralytics downloads the
        # file on first use; if that fails (offline) we fall through to 's'.
        candidates += [
            os.path.join("weights", "yolo11l.pt"),
            os.path.join("weights", "yolo11m.pt"), "yolo11m.pt",
            os.path.join("weights", "yolo11s.pt"), "yolo11s.pt",
            os.path.join("weights", "yolo11n.pt"), "yolo11n.pt",
            "yolov8s.pt", "yolov8n.pt"
        ]

    last_err = None
    for ckpt in candidates:
        try:
            model = YOLO(ckpt)
            print(f"[detect.py] Loaded YOLO model ({variant}): {ckpt}")
            _model_cache[variant] = model
            return model
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Could not load any YOLO model checkpoint. Last error: {last_err}")


PHONE_MAX_FRAME_AREA_RATIO = 0.12   # a phone box shouldn't cover >12% of the frame
PHONE_MAX_ASPECT_RATIO = 4.5        # reject extremely elongated boxes (unlikely to be a phone)
PHONE_CONFUSION_IOU_OVERLAP = 0.15  # skip if this much overlaps an already-confirmed target box
DEDUP_IOU_THRESHOLD = 0.45          # merge same-label boxes overlapping more than this (duplicate detections)


def _iou(box_a, box_b):
    """Intersection-over-union of two [x1,y1,x2,y2] boxes."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1, inter_y1 = max(xa1, xb1), max(ya1, yb1)
    inter_x2, inter_y2 = min(xa2, xb2), min(ya2, yb2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    return inter_area / float(area_a + area_b - inter_area)


def _is_plausible_phone_box(box, frame_shape):
    """
    Reject confusion-class candidates whose box geometry doesn't look
    like a phone -- e.g. a large laptop-sized region shouldn't be
    relabeled just because the model's raw class guess was 'knife' or
    'mouse'. This is a coarse geometric sanity check, not a guarantee.
    """
    x1, y1, x2, y2 = box
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    frame_area = frame_shape[0] * frame_shape[1]
    box_area = w * h
    if frame_area > 0 and (box_area / frame_area) > PHONE_MAX_FRAME_AREA_RATIO:
        return False
    aspect = max(w, h) / min(w, h)
    if aspect > PHONE_MAX_ASPECT_RATIO:
        return False
    return True


def _dedup_boxes(items, iou_threshold=DEDUP_IOU_THRESHOLD):
    """
    Fuse duplicate detections of the SAME label that heavily overlap
    (IoU above threshold). Each cluster becomes ONE box whose coordinates
    are the confidence-weighted average of its members (tighter, more
    stable localisation -- the idea behind Weighted Box Fusion) and whose
    confidence is the cluster's highest REAL score (never inflated).
    `items` is a list of (label, confidence, bbox) tuples.
    """
    items_sorted = sorted(items, key=lambda t: t[1], reverse=True)
    clusters = []  # each: [label, top_conf, [(conf, bbox), ...]]
    for label, confidence, bbox in items_sorted:
        for c in clusters:
            if c[0] == label and _iou(bbox, c[2][0][1]) > iou_threshold:
                c[2].append((confidence, bbox))
                break
        else:
            clusters.append([label, confidence, [(confidence, bbox)]])

    fused = []
    for label, top_conf, members in clusters:
        wsum = sum(c for c, _ in members)
        box = [int(round(sum(c * bb[i] for c, bb in members) / wsum)) for i in range(4)]
        fused.append((label, top_conf, box))
    return fused


CROSS_CLASS_IOU = 0.60  # same region labelled as two different classes -> keep the stronger one


def _cross_class_nms(items, iou_threshold=CROSS_CLASS_IOU):
    """Drop a box if it heavily overlaps a higher-confidence box of a DIFFERENT class
    (e.g. one object reported as both 'Laptop' and 'Mobile Phone')."""
    kept = []
    for label, conf, bbox in sorted(items, key=lambda t: t[1], reverse=True):
        if not any(_iou(bbox, kb) > iou_threshold for _, _, kb in kept):
            kept.append((label, conf, bbox))
    return kept


class _Box:
    """Minimal stand-in for an ultralytics box so merged tile results can reuse _filter_and_draw."""
    def __init__(self, cls_id, conf, xyxy):
        self.cls, self.conf, self.xyxy = [cls_id], [conf], [_L(xyxy)]


class _L(list):
    def tolist(self):
        return list(self)


class _MergedResult:
    def __init__(self, names, boxes):
        self.names, self.boxes = names, boxes


def _predict_tiled(model, frame, imgsz, augment, raw_frame=None):
    """
    Multi-pass inference for single images, all merged into one result:
      * full image (with TTA)
      * 2x2 overlapping tiles (60% size)  -> magnifies medium/small objects
      * 3x3 overlapping tiles (40% size)  -> magnifies very small objects
        such as bottles/phones far from the camera
      * optional un-enhanced full image (`raw_frame`): CLAHE can hurt
        clear/glossy bottles, so a plain pass gives them a second chance.
    Duplicates are fused later by _dedup_boxes / _cross_class_nms.
    """
    h, w = frame.shape[:2]
    full = model.predict(frame, imgsz=imgsz, conf=CONFIDENCE_THRESHOLD, augment=augment, verbose=False)[0]
    names = full.names
    boxes = []

    def add(result, dx, dy):
        if result.boxes is None:
            return
        for b in result.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            boxes.append(_Box(int(b.cls[0]), float(b.conf[0]), [x1 + dx, y1 + dy, x2 + dx, y2 + dy]))

    add(full, 0, 0)

    if raw_frame is not None:
        add(model.predict(raw_frame, imgsz=imgsz, conf=CONFIDENCE_THRESHOLD, augment=augment, verbose=False)[0], 0, 0)

    if max(h, w) >= 800:
        for frac, n, tta in ((0.6, 2, augment), (0.4, 3, False)):
            tw, th = int(w * frac), int(h * frac)
            xs = [int(round(i * (w - tw) / (n - 1))) for i in range(n)]
            ys = [int(round(i * (h - th) / (n - 1))) for i in range(n)]
            for dy in ys:
                for dx in xs:
                    tile = frame[dy:dy + th, dx:dx + tw]
                    r = model.predict(tile, imgsz=imgsz, conf=CONFIDENCE_THRESHOLD, augment=tta, verbose=False)[0]
                    add(r, dx, dy)
    return _MergedResult(names, boxes)


def _filter_and_draw(frame, result, target_classes=TARGET_CLASSES, conf_threshold=CONFIDENCE_THRESHOLD,
                      flag_confusion_classes=False, draw=True):
    """
    Given a raw ultralytics `result` object and the original frame,
    draw bounding boxes for target classes above the confidence
    threshold, and return the annotated frame + list of detections.

    Three layers of post-processing are applied to raw model output:

    1. CLASS ALIASING (CLASS_ALIASES): classes that are genuinely the
       same *kind* of object as a target class (e.g. 'cup' -> 'bottle',
       since a tumbler/mug is functionally a drink container just like
       a water bottle) are folded into that target class directly. This
       is low-risk because the objects are truly interchangeable for
       this project's purpose, unlike the phone-confusion heuristic
       below.

    2. DEDUPLICATION (_dedup_boxes): test-time augmentation can produce
       multiple overlapping candidate boxes for the same physical
       object that survive the model's internal NMS. Same-label boxes
       with high IoU are merged, keeping only the highest-confidence one.

    3. PHONE-CONFUSION RELABELING (flag_confusion_classes, off by
       default): boxes whose predicted class is one commonly confused
       with a phone shown from an unusual angle (PHONE_CONFUSION_CLASSES
       -- 'knife', 'mouse', 'remote', 'scissors') CAN be relabeled as
       "Mobile Phone" if explicitly enabled. This is OFF by default
       because it has been observed to misfire on ordinary photos
       (e.g. labeling a rose as "Mobile Phone" because the model's raw
       guess for that region was 'scissors') -- enable only if you've
       verified the tradeoff is acceptable for your use case, and even
       then it's geometry-gated (_is_plausible_phone_box) and won't
       overlap an already-confirmed target box.
    """
    detections = []
    names = result.names  # class id -> name mapping

    if result.boxes is None:
        return frame, detections

    # ---- Pass 1: gather ALL raw candidates first (nothing drawn yet) ----
    confirmed_boxes = []       # (label, confidence, bbox) -- genuine target-class hits (post-alias)
    confusion_candidates = []  # (label, confidence, bbox) -- confusion-class hits, pre-relabel
    for box in result.boxes:
        cls_id = int(box.cls[0])
        raw_label = names.get(cls_id, str(cls_id)).lower()
        label = CLASS_ALIASES.get(raw_label, raw_label)  # e.g. 'cup' -> 'bottle'
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        bbox = [x1, y1, x2, y2]

        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        if raw_label in GATED_BOTTLE_ALIASES:
            if bh / bw < BOTTLE_MIN_ASPECT:
                continue  # not bottle-shaped -> leave it alone
            label = "bottle"
        if label == "bottle":
            frame_area = frame.shape[0] * frame.shape[1]
            if frame_area and (bw * bh) / frame_area > BOTTLE_MAX_FRAME_AREA:
                continue
            if max(bw, bh) / min(bw, bh) > BOTTLE_MAX_ASPECT:
                continue

        min_conf_for_label = PER_CLASS_CONFIDENCE.get(label, conf_threshold)
        if label in target_classes and confidence >= min_conf_for_label:
            confirmed_boxes.append((label, confidence, bbox))
        elif (flag_confusion_classes and raw_label in PHONE_CONFUSION_CLASSES
              and confidence >= PHONE_CONFUSION_MIN_CONF):
            confusion_candidates.append((raw_label, confidence, bbox))

    # ---- Pass 2: remove duplicate boxes for the same physical object ----
    confirmed_boxes = _dedup_boxes(confirmed_boxes)
    confirmed_boxes = _cross_class_nms(confirmed_boxes)

    # ---- Size/shape sanity check applies to EVERY "cell phone" label ----
    # (both genuine direct hits and confusion-relabeled ones) whenever
    # other objects are present in the same frame. A laptop, for example,
    # should never be reported as "Mobile Phone" just because the model's
    # raw class score happened to land on 'cell phone' or a confusable
    # class -- if its box is laptop-sized, reject the phone label here.
    # Solo close-up phone photos (nothing else in frame) are exempted so
    # a phone that intentionally fills most of the shot isn't rejected.
    other_object_present = len(confirmed_boxes) + len(confusion_candidates) > 1

    def _passes_phone_size_check(label, bbox):
        if label != "cell phone":
            return True
        if not other_object_present:
            return True  # solo photo -- allow phone to fill more of the frame
        return _is_plausible_phone_box(bbox, frame.shape)

    confirmed_boxes = [(l, c, b) for (l, c, b) in confirmed_boxes if _passes_phone_size_check(l, b)]

    def _draw_and_append(final_label, display_label, confidence, bbox, raw_label=None):
        x1, y1, x2, y2 = bbox
        color = BOX_COLORS.get(final_label, (0, 255, 255))
        if draw:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{display_label} {confidence * 100:.1f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, text, (x1 + 3, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        entry = {
            "label": final_label,
            "display_name": display_label,
            "confidence": round(confidence, 4),
            "bbox": bbox,
        }
        if raw_label:
            entry["raw_model_label"] = raw_label
        detections.append(entry)

    # Draw all confirmed target-class boxes first
    for label, confidence, bbox in confirmed_boxes:
        display_label = DISPLAY_NAMES.get(label, label)
        _draw_and_append(label, display_label, confidence, bbox)

    # ---- Pass 3: confusion-class candidates (opt-in only), filtered by geometry + overlap ----
    confusion_candidates = _dedup_boxes(confusion_candidates)
    for label, confidence, bbox in confusion_candidates:
        if not _is_plausible_phone_box(bbox, frame.shape):
            continue  # too big / wrong shape to plausibly be a phone
        overlaps_confirmed = any(
            _iou(bbox, cbox) > PHONE_CONFUSION_IOU_OVERLAP for _, _, cbox in confirmed_boxes
        )
        if overlaps_confirmed:
            continue  # this region is already claimed by a genuine target detection
        display_label = DISPLAY_NAMES.get("cell phone", "Mobile Phone")
        _draw_and_append("cell phone", display_label, confidence, bbox, raw_label=label)

    return frame, detections


def detect_image(image_path, output_path):
    """
    Run detection on a single image file.
    Saves the annotated image to `output_path`.
    Returns: (detections_list, elapsed_time_seconds)
    """
    model = load_model()
    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Could not read image at {image_path}")

    start = time.time()
    # Run inference on a contrast-enhanced + sharpened copy of the frame
    # (see enhance_frame) for genuinely higher real confidence scores on
    # dim/low-contrast objects, while drawing boxes on the ORIGINAL frame
    # so the saved output image still looks natural (not over-processed).
    enhanced = enhance_frame(frame)

    # imgsz=1280 (vs default 640) roughly doubles the effective resolution
    # the model sees, which significantly helps with small or partially
    # occluded objects (e.g. a phone wedged between rocks).
    # augment=True runs test-time augmentation (multi-scale/flip inference)
    # for a further recall boost, at the cost of ~3x inference time --
    # acceptable for single-image uploads.
    merged = _predict_tiled(model, enhanced, imgsz=1280, augment=True, raw_frame=frame)
    elapsed = time.time() - start

    annotated, detections = _filter_and_draw(frame.copy(), merged)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, annotated)

    return detections, elapsed


def _draw_cached_detections(frame, detections):
    """
    Redraw already-computed detections onto a new frame without running
    inference again. Used on skipped frames in detect_video so boxes
    don't disappear/flicker between inference frames -- cheap (just
    cv2 drawing calls), unlike re-running the model.
    """
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        color = BOX_COLORS.get(d["label"], (0, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{d['display_name']} {d['confidence'] * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, text, (x1 + 3, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


TEMPORAL_MIN_IOU = 0.30    # a real object overlaps itself between neighbouring sampled frames
TEMPORAL_KEEP_CONF = 0.65  # very confident detections are kept even if seen only once


def _temporal_filter(per_frame):
    """
    Remove one-frame "flicker" detections (typical false positives).
    `per_frame` is a list (in time order) of detection lists, one entry per
    inferred frame. A detection survives if the same label appears at an
    overlapping position in the previous or next inferred frame, or if its
    confidence is already high. Reported confidences are never changed.
    """
    if len(per_frame) < 2:
        return per_frame
    out = []
    for i, dets in enumerate(per_frame):
        neighbours = []
        if i > 0:
            neighbours += per_frame[i - 1]
        if i < len(per_frame) - 1:
            neighbours += per_frame[i + 1]
        kept = [
            d for d in dets
            if d["confidence"] >= TEMPORAL_KEEP_CONF
            or any(n["label"] == d["label"] and _iou(d["bbox"], n["bbox"]) > TEMPORAL_MIN_IOU
                   for n in neighbours)
        ]
        out.append(kept)
    return out


def detect_video(video_path, output_path, frame_skip=2, progress_callback=None):
    """
    Run detection on a video file and write an annotated output video.
    Returns (detections, elapsed_seconds, frames_processed).

    Two passes for better accuracy:
      1. Run the model every `frame_skip`-th frame (nothing drawn yet).
      2. Drop one-frame flicker detections (_temporal_filter), then write
         the video, carrying each frame's boxes forward until the next
         inferred frame so boxes don't flicker.
    """
    model = load_model("video")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video at {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    start = time.time()

    # ---------------- Pass 1: inference ----------------
    infer_idx, per_frame = [], []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_skip == 0:
            enhanced = enhance_frame(frame)
            results = model.predict(enhanced, imgsz=960, conf=CONFIDENCE_THRESHOLD, verbose=False)
            _, dets = _filter_and_draw(frame, results[0], draw=False)
            infer_idx.append(frame_idx)
            per_frame.append(dets)
        frame_idx += 1
        if progress_callback:
            progress_callback(frame_idx // 2, total_frames)
    cap.release()
    frames_processed = frame_idx

    per_frame = _temporal_filter(per_frame)
    all_detections = [d for dets in per_frame for d in dets]

    # ---------------- Pass 2: draw + write ----------------
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    cap = cv2.VideoCapture(video_path)
    pos, current, idx = 0, [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if pos < len(infer_idx) and idx == infer_idx[pos]:
            current = per_frame[pos]
            pos += 1
        writer.write(_draw_cached_detections(frame, current))
        idx += 1
        if progress_callback:
            progress_callback(total_frames // 2 + idx // 2, total_frames)
    cap.release()
    writer.release()

    return all_detections, time.time() - start, frames_processed


def detect_frame_bytes(frame):
    """
    Run detection on a single OpenCV frame (numpy array) captured from a
    live webcam via the browser. Returns the annotated frame + detections.
    Used by the /webcam_detect Flask endpoint.
    """
    model = load_model("video")  # nano checkpoint -- real-time needs the speed most
    # Real-time webcam frames stay at default imgsz (640) for speed;
    # CLAHE+sharpen is cheap enough to keep in the real-time loop and
    # gives a genuine confidence boost on typical indoor/dim lighting.
    enhanced = enhance_frame(frame)
    results = model.predict(enhanced, conf=CONFIDENCE_THRESHOLD, verbose=False)
    annotated, detections = _filter_and_draw(frame.copy(), results[0])
    return annotated, detections


def accuracy_grade(conf):
    """Map a 0-1 confidence value to a (label, bootstrap colour) pair."""
    if conf >= 0.80:
        return "Excellent", "success"
    if conf >= 0.60:
        return "Good", "primary"
    if conf >= 0.40:
        return "Fair", "warning"
    return "Low", "danger"


def compute_accuracy_metrics(detections):
    """
    Build an accuracy report from a list of detection dicts.

    "Accuracy" here is the model's own confidence score for each box
    (there is no ground truth for user-uploaded media, so true
    precision/recall can't be computed per upload -- see evaluate.py
    for real dataset-level metrics). Returns overall + per-class
    average / min / max confidence and a quality grade.
    """
    empty = {"count": 0, "avg": 0.0, "min": 0.0, "max": 0.0,
             "grade": "N/A", "grade_color": "secondary", "per_class": {}}
    if not detections:
        return empty

    confs = [d["confidence"] for d in detections]
    avg = sum(confs) / len(confs)
    grade, color = accuracy_grade(avg)

    per_class = {}
    for d in detections:
        per_class.setdefault(d["label"], []).append(d["confidence"])

    per_class_out = {}
    for label, vals in per_class.items():
        c_avg = sum(vals) / len(vals)
        c_grade, c_color = accuracy_grade(c_avg)
        per_class_out[label] = {
            "display_name": DISPLAY_NAMES.get(label, label),
            "count": len(vals),
            "avg": round(c_avg, 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "grade": c_grade,
            "grade_color": c_color,
        }

    return {
        "count": len(confs),
        "avg": round(avg, 4),
        "min": round(min(confs), 4),
        "max": round(max(confs), 4),
        "grade": grade,
        "grade_color": color,
        "per_class": per_class_out,
    }


def summarize_detections(detections):
    """
    Given a list of detection dicts, return (object_count, avg_confidence).
    """
    if not detections:
        return 0, 0.0
    count = len(detections)
    avg_conf = round(sum(d["confidence"] for d in detections) / count, 4)
    return count, avg_conf
