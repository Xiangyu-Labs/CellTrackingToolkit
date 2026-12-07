"""YOLO-SAM-Refine (YSR) cell segmentation.

Three models work in sequence on every image:

1. the scout (a YOLO11 segmentation model) proposes cells, keeping every
   proposal scored at or above ``tau``;
2. a frozen SAM ViT-H re-draws each proposal from its box; the proposals and
   the SAM masks are painted into an evidence image [I, D, S]
   (I = the grey image, D = proposal scores, S = SAM masks weighted by score
   and by how well SAM and the scout agree);
3. the referee (a second YOLO11 model trained on evidence images) gives the
   final cells, keeping those scored at or above ``conf``.

Both YOLO models use flip test-time augmentation (the referee all eight
rotations and flips); views are fused by mask overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

# Apple GPUs: run the few operations PyTorch lacks there on the CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

SCOUT_FILE = "ysr-scout.pt"
REFEREE_FILE = "ysr-referee.pt"
SAM_FILE = "sam_vit_h_4b8939.pth"
MODEL_FILES = (SCOUT_FILE, REFEREE_FILE, SAM_FILE)


@dataclass(frozen=True)
class YSRParameters:
    tau: float = 0.041652411222457886  # scout score kept as a proposal (recall 0.90 on validation)
    conf: float = 0.185                # final score (best F1 on validation)
    imgsz: int = 1024
    max_det: int = 300
    scout_iou: float = 0.6             # NMS and view fusion, scout
    referee_iou: float = 0.5           # NMS and view fusion, referee
    sam_batch: int = 64


SCOUT_VIEWS = ("", "h", "v")
REFEREE_VIEWS = ("", "h", "v", "hv", "t", "th", "tv", "thv")


@dataclass
class Instances:
    boxes: np.ndarray   # (N, 4) xyxy, pixels
    masks: np.ndarray   # (N, H, W) bool
    scores: np.ndarray  # (N,)

    def __len__(self) -> int:
        return len(self.scores)

    def keep(self, selection: np.ndarray) -> "Instances":
        return Instances(self.boxes[selection], self.masks[selection], self.scores[selection])


def pick_device(requested: str | None = None) -> str:
    """CUDA if present, then Apple GPU, else CPU. Ultralytics device names."""
    if requested:
        return requested
    import torch

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _torch_device(device: str) -> str:
    return f"cuda:{device}" if device.isdigit() else device


def load_grey(path: str | Path) -> np.ndarray:
    """Greyscale uint8 (H, W); colour overlays are folded into grey."""
    data = np.fromfile(str(path), dtype=np.uint8)  # also reads non-ASCII paths on Windows
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _forward(image: np.ndarray, ops: str) -> np.ndarray:
    for op in ops:
        if op == "h":
            image = image[:, ::-1]
        elif op == "v":
            image = image[::-1]
        else:
            image = image.transpose(1, 0, *range(2, image.ndim))
    return np.ascontiguousarray(image)


def _undo(instances: Instances, ops: str) -> Instances:
    boxes, masks = instances.boxes.copy(), instances.masks
    for op in reversed(ops):
        height, width = masks.shape[1], masks.shape[2]
        if op == "h":
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            masks = masks[:, :, ::-1]
        elif op == "v":
            boxes[:, [1, 3]] = height - boxes[:, [3, 1]]
            masks = masks[:, ::-1, :]
        else:
            boxes = boxes[:, [1, 0, 3, 2]]
            masks = masks.transpose(0, 2, 1)
    return Instances(boxes, np.ascontiguousarray(masks), instances.scores)


def _to_instances(result) -> Instances:
    height, width = result.orig_shape
    if result.masks is None or len(result.boxes) == 0:
        return Instances(np.zeros((0, 4), np.float32), np.zeros((0, height, width), bool), np.zeros(0, np.float32))
    return Instances(
        result.boxes.xyxy.cpu().numpy().astype(np.float32),
        result.masks.data.cpu().numpy() > 0.5,
        result.boxes.conf.cpu().numpy().astype(np.float32),
    )


def _merge_views(views: list[Instances], iou: float, max_det: int, device: str) -> Instances:
    """Greedy clustering of all views by mask IoU, best score first. A cluster keeps
    its best mask; its score is the summed score of its members (at most one per
    view) divided by the number of views."""
    present = [view for view in views if len(view)]
    if not present:
        return views[0]
    import torch

    boxes = np.concatenate([view.boxes for view in present])
    masks = np.concatenate([view.masks for view in present])
    scores = np.concatenate([view.scores for view in present])
    origin = np.concatenate([np.full(len(view), index) for index, view in enumerate(present)])
    cuda = device.isdigit()
    small = torch.from_numpy(np.ascontiguousarray(masks[:, ::4, ::4])).reshape(len(masks), -1)
    small = small.to(_torch_device(device)).half() if cuda else small.float()
    inter = (small @ small.T).float()
    area = small.float().sum(1)
    overlap = (inter / (area[:, None] + area[None] - inter).clamp(min=1)).cpu().numpy()
    used = np.zeros(len(scores), bool)
    keep, fused = [], []
    for i in np.argsort(-scores):
        if used[i]:
            continue
        candidates = np.flatnonzero((overlap[i] >= iou) & ~used)
        members, seen = [], set()
        for j in candidates[np.argsort(-scores[candidates])]:
            if origin[j] not in seen:
                seen.add(origin[j])
                members.append(j)
        used[candidates] = True
        keep.append(i)
        fused.append(scores[members].sum() / len(views))
        if len(keep) >= max_det:
            break
    keep = np.asarray(keep)
    return Instances(boxes[keep], masks[keep], np.asarray(fused, np.float32))


class YSRSegmenter:
    def __init__(self, models_dir: Path, device: str | None = None, parameters: YSRParameters = YSRParameters()):
        from segment_anything import SamPredictor, sam_model_registry
        from ultralytics import YOLO

        models_dir = Path(models_dir)
        missing = [name for name in MODEL_FILES if not (models_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing YSR model files in {models_dir}: {', '.join(missing)}")
        self.parameters = parameters
        self.device = pick_device(device)
        self.scout = YOLO(str(models_dir / SCOUT_FILE))
        self.referee = YOLO(str(models_dir / REFEREE_FILE))
        sam = sam_model_registry["vit_h"](checkpoint=str(models_dir / SAM_FILE))
        sam.to(_torch_device(self.device)).eval()
        for parameter in sam.parameters():
            parameter.requires_grad_(False)
        self.sam = SamPredictor(sam)

    def _predict(self, model, image: np.ndarray, views: tuple[str, ...], conf: float, iou: float) -> Instances:
        p = self.parameters
        merged = []
        for ops in views:  # one call per view: transposed views have another shape (letterbox padding)
            result = model.predict(
                _forward(image, ops), conf=conf, iou=iou, max_det=p.max_det,
                imgsz=p.imgsz, retina_masks=True, device=self.device, verbose=False,
            )[0]
            merged.append(_undo(_to_instances(result), ops))
        return _merge_views(merged, iou, p.max_det, self.device)

    def _shape_evidence(self, grey: np.ndarray, proposals: Instances) -> np.ndarray:
        """S = max_i s_i * a_i * p_i with p_i the SAM probability map of box i and
        a_i the IoU of the binarised SAM mask with the scout mask."""
        import torch

        height, width = grey.shape
        evidence = np.zeros((height, width), np.float32)
        if len(proposals) == 0:
            return evidence
        self.sam.set_image(np.repeat(grey[..., None], 3, axis=2))
        boxes = np.asarray(proposals.boxes, np.float32)
        step = self.parameters.sam_batch
        with torch.no_grad():
            for start in range(0, len(boxes), step):
                batch = torch.as_tensor(boxes[start:start + step], dtype=torch.float32, device=self.sam.device)
                batch = self.sam.transform.apply_boxes_torch(batch, (height, width))
                logits, _quality, _ = self.sam.predict_torch(
                    point_coords=None, point_labels=None, boxes=batch, multimask_output=False, return_logits=True,
                )
                probability = torch.sigmoid(logits[:, 0]).float().cpu().numpy()
                sam_masks = (probability > 0.5).reshape(len(probability), -1)
                scout_masks = proposals.masks[start:start + len(probability)].reshape(len(probability), -1)
                inter = (sam_masks & scout_masks).sum(1)
                union = sam_masks.sum(1) + scout_masks.sum(1) - inter
                weight = proposals.scores[start:start + len(probability)] * inter / np.maximum(union, 1)
                np.maximum(evidence, (probability * weight[:, None, None].astype(np.float32)).max(0), out=evidence)
        return evidence

    def segment(self, path: Path) -> Instances:
        try:
            return self._segment(path)
        except (RuntimeError, NotImplementedError):
            if self.device != "mps":
                raise
            # The Apple GPU could not run a step: continue on the CPU.
            self.device = "cpu"
            self.sam.model.to("cpu")
            return self._segment(path)

    def _segment(self, path: Path) -> Instances:
        p = self.parameters
        grey = load_grey(path)
        height, width = grey.shape
        scout = self._predict(self.scout, cv2.merge([grey, grey, grey]), SCOUT_VIEWS, 0.001, p.scout_iou)
        proposals = scout.keep(scout.scores >= p.tau)
        detection = (
            (proposals.masks * proposals.scores[:, None, None]).max(0).astype(np.float32)
            if len(proposals) else np.zeros((height, width), np.float32)
        )
        shape = self._shape_evidence(grey, proposals)

        def quantise(values: np.ndarray) -> np.ndarray:
            return np.clip(np.round(values * 255.0), 0, 255).astype(np.uint8)

        evidence = np.dstack([quantise(shape), quantise(detection), grey])  # BGR order of [I, D, S]
        cells = self._predict(self.referee, evidence, REFEREE_VIEWS, 0.01, p.referee_iou)
        return cells.keep(cells.scores >= p.conf)


def polygon_lines(instances: Instances) -> list[str]:
    """One YOLO segmentation line per cell: class 0 and the normalised outline
    (largest outer contour of the mask)."""
    lines = []
    if len(instances) == 0:
        return lines
    height, width = instances.masks.shape[1:]
    for mask in instances.masks:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float)
        if len(contour) < 3:
            continue
        contour[:, 0] /= width
        contour[:, 1] /= height
        lines.append("0 " + " ".join(f"{value:.6f}" for value in contour.ravel()))
    return lines


def iter_segment(segmenter: YSRSegmenter, paths: list[Path]) -> Iterator[tuple[Path, Instances]]:
    for path in paths:
        yield path, segmenter.segment(path)
