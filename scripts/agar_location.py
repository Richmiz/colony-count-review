"""Point-supervised AGAR counter. A plate count is the sum of local rates."""
import hashlib
import json
import math

import torch
from torch import nn

from audit_dataset_metadata import AGAR_BASE, annotation_counts, download

COCO_SHA = "85b356edf9e7e78f258bdca0859bf6d04ed6e3590e9fffcd43215c7b88035b0a"
SIDE = 320
STRIDE = 4


def training_points(records, raw=None):
    if raw is None:
        raw, _ = download(AGAR_BASE + "coco_annotations.json")
    if hashlib.sha256(raw).hexdigest() != COCO_SHA:
        raise ValueError("Pinned AGAR annotations changed.")
    return index_points(records, json.loads(raw))


def index_points(records, coco):
    if any(r["role"] != "agar_train" for r in records):
        raise ValueError("Only AGAR training plates may supply location targets.")
    microbes = {c["id"] for c in coco["categories"] if c["supercategory"] == "microbes"}
    images, counts, _ = annotation_counts(coco, lambda c: c["id"] in microbes)
    points = {}
    for row in records:
        name = row["filename"]
        key = int(name.removesuffix(".jpg"))
        image = images[key]
        if name in points or image["file_name"] != name or counts[key] != int(row["reference_count"]):
            raise ValueError(f"Annotation and frozen count disagree: {name}")
        points[name] = ((image["width"], image["height"]), [])
    invalid = set()
    for box in coco["annotations"]:
        name = images[box["image_id"]]["file_name"]
        if name not in points or box["category_id"] not in microbes:
            continue
        (width, height), centers = points[name]
        x, y, w, h = box["bbox"]
        cx, cy = x + w / 2, y + h / 2
        if (w <= 0 or h <= 0 or not (0 <= cx < width and 0 <= cy < height)
                or box.get("ignore") or box.get("iscrowd")):
            invalid.add(name)
        else:
            centers.append((cx, cy))
    for name in invalid:
        points[name] = (points[name][0], None)
    return points


def target_map(info, original):
    """Match Pillow's centered pad. Repeated centers increment the same cell."""
    size, centers = info
    if original.size != size or original.getexif().get(274, 1) != 1:
        raise ValueError("Image dimensions or EXIF orientation disagree with the annotation frame.")
    target = torch.zeros((SIDE // STRIDE, SIDE // STRIDE))
    if centers is None:
        return target, False
    width, height = size
    ratio = width / height
    w, h = (SIDE, round(height / width * SIDE)) if ratio > 1 else (round(ratio * SIDE), SIDE)
    dx, dy = round((SIDE - w) / 2), round((SIDE - h) / 2)
    for x, y in centers:
        target[int((y * h / height + dy) / STRIDE), int((x * w / width + dx) / STRIDE)] += 1
    return target, True


class LocationCounter(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for out, stride, dilation in [(24, 2, 1), (32, 1, 1), (48, 2, 1),
                                      (64, 1, 1), (64, 1, 2), (64, 1, 3), (32, 1, 1)]:
            layers.extend([nn.Conv2d(channels, out, 3, stride, padding=dilation, dilation=dilation,
                                     bias=False), nn.BatchNorm2d(out), nn.ReLU()])
            channels = out
        head = nn.Conv2d(channels, 1, 1)
        nn.init.constant_(head.bias, -6.0)
        self.net = nn.Sequential(*layers, head)

    def rates(self, x):
        return nn.functional.softplus(self.net(x).squeeze(1))

    def forward(self, x):
        # Shared four-view evaluator expects log(1 + count).
        return self.rates(x).sum((1, 2)).log1p()


def objective(rates, targets, valid, counts):
    # Poisson count likelihood plus conditional multinomial location likelihood.
    total = rates.sum((1, 2))
    log_total = total.clamp_min(1e-12).log()
    count_loss = total - counts * log_total
    spatial = counts * log_total - (targets * rates.clamp_min(1e-12).log()).sum((1, 2))
    return (count_loss + torch.where(valid, spatial, 0.0)).mean()


def train_epoch(model, optimizer, batches, image_tensor):
    model.train()
    total = 0.0
    for images, counts, _, targets, valid in batches:
        optimizer.zero_grad(set_to_none=True)
        rates = model.rates(image_tensor(images))
        loss = objective(rates, targets.to(rates.device), valid.to(rates.device),
                         counts.float().to(rates.device))
        if not math.isfinite(loss.item()):
            raise RuntimeError("Nonfinite location training loss.")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(counts)
    return total / len(batches.dataset)
