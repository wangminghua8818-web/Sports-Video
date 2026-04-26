from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


@dataclass(frozen=True)
class RegimeConfig:
    burst_max_frames: int = 8
    execution_max_frames: int = 20


@dataclass
class Tube:
    video_id: str
    label: str
    start_frame: int
    end_frame: int
    boxes: Dict[int, List[float]]
    score: float | None = None

    @classmethod
    def from_dict(cls, item: Dict[str, Any]) -> "Tube":
        return cls(
            video_id=str(item["video_id"]),
            label=str(item["label"]),
            start_frame=int(item["start_frame"]),
            end_frame=int(item["end_frame"]),
            boxes={int(k): [float(x) for x in v] for k, v in item["boxes"].items()},
            score=float(item["score"]) if "score" in item else None,
        )

    @property
    def duration(self) -> int:
        return self.end_frame - self.start_frame + 1


def duration_to_regime(duration: int, cfg: RegimeConfig) -> str:
    if duration <= cfg.burst_max_frames:
        return "burst"
    if duration <= cfg.execution_max_frames:
        return "execution"
    return "context"


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_intersection(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def tube_iou(pred: Tube, gt: Tube) -> float:
    if pred.video_id != gt.video_id or pred.label != gt.label:
        return 0.0

    frames = set(pred.boxes.keys()) | set(gt.boxes.keys())
    inter_sum, union_sum = 0.0, 0.0

    for f in frames:
        pb = pred.boxes.get(f)
        gb = gt.boxes.get(f)
        if pb is not None and gb is not None:
            inter = box_intersection(pb, gb)
            union = box_area(pb) + box_area(gb) - inter
        elif pb is not None:
            inter, union = 0.0, box_area(pb)
        else:
            inter, union = 0.0, box_area(gb)
        inter_sum += inter
        union_sum += union

    return inter_sum / union_sum if union_sum > 0 else 0.0


def voc_ap(recalls, precisions):
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def ap_for_class(predictions: List[Tube], ground_truth: List[Tube], iou_thr: float):
    if not ground_truth:
        return float("nan")

    predictions = sorted(predictions, key=lambda x: float(x.score or 0.0), reverse=True)
    gt_by_video = defaultdict(list)
    for gt in ground_truth:
        gt_by_video[gt.video_id].append(gt)

    matched = {(video_id, i): False for video_id, items in gt_by_video.items() for i in range(len(items))}
    tp = np.zeros(len(predictions))
    fp = np.zeros(len(predictions))

    for i, pred in enumerate(predictions):
        candidates = gt_by_video.get(pred.video_id, [])
        best_iou, best_idx = 0.0, -1
        for j, gt in enumerate(candidates):
            iou = tube_iou(pred, gt)
            if iou > best_iou:
                best_iou, best_idx = iou, j

        if best_iou >= iou_thr and best_idx >= 0 and not matched[(pred.video_id, best_idx)]:
            tp[i] = 1.0
            matched[(pred.video_id, best_idx)] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / max(len(ground_truth), 1)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    return voc_ap(recalls, precisions)


def evaluate(pred_json: Iterable[Dict[str, Any]], gt_json: Iterable[Dict[str, Any]], iou_thr: float, cfg: RegimeConfig):
    predictions = [Tube.from_dict(x) for x in pred_json]
    ground_truth = [Tube.from_dict(x) for x in gt_json]
    labels = sorted({g.label for g in ground_truth})
    output = {}

    for regime in ["all", "burst", "execution", "context"]:
        if regime == "all":
            gt_subset = ground_truth
        else:
            gt_subset = [g for g in ground_truth if duration_to_regime(g.duration, cfg) == regime]

        valid = {(g.video_id, g.label) for g in gt_subset}
        pred_subset = [p for p in predictions if (p.video_id, p.label) in valid]

        ap_by_class = {}
        for label in labels:
            gt_label = [g for g in gt_subset if g.label == label]
            pred_label = [p for p in pred_subset if p.label == label]
            ap = ap_for_class(pred_label, gt_label, iou_thr)
            if not np.isnan(ap):
                ap_by_class[label] = ap

        output[regime] = {
            "num_gt": len(gt_subset),
            "mAP": float(np.mean(list(ap_by_class.values()))) if ap_by_class else float("nan"),
            "ap_by_class": ap_by_class,
        }

    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--iou-thr", type=float, default=0.5)
    parser.add_argument("--burst-max-frames", type=int, default=8)
    parser.add_argument("--execution-max-frames", type=int, default=20)
    args = parser.parse_args()

    gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
    pred = json.loads(Path(args.predictions).read_text(encoding="utf-8"))

    result = evaluate(
        pred,
        gt,
        iou_thr=args.iou_thr,
        cfg=RegimeConfig(args.burst_max_frames, args.execution_max_frames),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
