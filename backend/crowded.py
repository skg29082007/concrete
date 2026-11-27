"""Local instance detection for crowded aggregate photographs."""
from hashlib import file_digest
import logging
from pathlib import Path
import sys
from threading import Lock

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, find_objects, map_coordinates, maximum_filter

from .storage import ROOT

WEIGHTS_NAME = "IG2_coarse_grains.220425"
WEIGHTS_MD5 = "d2df30b1b5ad1e4758417a47dc744bd4"
CROWDED_WARNING = (
    "Crowded-photo detection estimates visible grain outlines. "
    "Review overlaps and exclude any outline that crosses a stone boundary."
)


def tile_starts(length, tile):
    count = 1 if length <= tile else int(np.ceil(1.2 * length / tile))
    return np.linspace(0, length - tile, count, dtype=int)


def network_fields(net, torch, gray, ratio):
    height, width = gray.shape
    low, high = np.percentile(gray, (1, 99))
    if high - low < 1:
        return None
    gray = (gray.astype(np.float32) - float(low)) / float(high - low)
    height, width = max(1, int(height * ratio)), max(1, int(width * ratio))
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_LINEAR)
    # A blank second channel and padded tiles match the grayscale Cellpose input convention.
    dh, dw = (-height) % 16, (-width) % 16
    top, left = 8 + dh // 2, 8 + dw // 2
    frame = np.pad(gray, ((top, 8 + dh - dh // 2), (left, 8 + dw - dw // 2)))
    rows, cols = frame.shape
    tile_h, tile_w = min(224, rows), min(224, cols)
    positions = [(y, x) for y in tile_starts(rows, tile_h) for x in tile_starts(cols, tile_w)]
    blended = np.zeros((3, rows, cols), np.float32)
    weights = np.zeros(frame.shape, np.float32)
    edge_y = np.hanning(tile_h + 2)[1:-1]
    edge_x = np.hanning(tile_w + 2)[1:-1]
    taper = (0.1 + 0.9 * np.outer(edge_y, edge_x)).astype(np.float32)
    with torch.inference_mode():
        for offset in range(0, len(positions), 8):
            batch = positions[offset:offset + 8]
            windows = np.zeros((len(batch), 2, tile_h, tile_w), np.float32)
            for index, (y, x) in enumerate(batch):
                windows[index, 0] = frame[y:y + tile_h, x:x + tile_w]
            fields = net(torch.from_numpy(windows))[0].cpu().numpy()
            for (y, x), field in zip(batch, fields, strict=True):
                rows_at, cols_at = slice(y, y + tile_h), slice(x, x + tile_w)
                blended[:, rows_at, cols_at] += field * taper
                weights[rows_at, cols_at] += taper
    return (blended / weights)[..., top:top + height, left:left + width]


def labels_from_fields(fields):
    """Group foreground pixels by the points where their predicted flows converge."""
    active = fields[2] > 0
    seeds_yx = np.nonzero(active)
    labels = np.zeros(active.shape, dtype=np.uint16)
    if not active.any():
        return labels
    flows = fields[:2] * active / 5
    positions = np.asarray(seeds_yx, dtype=np.float32)
    for _ in range(200):
        dy = map_coordinates(flows[0], positions, order=1, mode="nearest")
        dx = map_coordinates(flows[1], positions, order=1, mode="nearest")
        positions[0] = np.clip(positions[0] + dy, 0, active.shape[0] - 1)
        positions[1] = np.clip(positions[1] + dx, 0, active.shape[1] - 1)
    end_y, end_x = positions.astype(np.int32) + 5
    hits = np.zeros(tuple(n + 10 for n in active.shape), dtype=np.float32)
    np.add.at(hits, (end_y, end_x), 1)
    peak_y, peak_x = np.nonzero((hits > 10) & (hits == maximum_filter(hits, size=5)))
    order = np.argsort(hits[peak_y, peak_x])
    owners = np.zeros_like(hits, dtype=np.uint16)
    center = np.zeros((11, 11), dtype=bool)
    center[5, 5] = True
    for number, position in enumerate(order, start=1):
        y, x = peak_y[position], peak_x[position]
        region = np.s_[y - 5:y + 6, x - 5:x + 6]
        basin = binary_dilation(center, iterations=5, mask=hits[region] > 2)
        owners[region][basin] = number
    assigned = owners[end_y, end_x]
    counts = np.bincount(assigned)
    labels[seeds_yx] = np.where(counts[assigned] > active.size * 0.4, 0, assigned)
    return labels


def mask_flow_error(mask, network_flow):
    """Check that the tentative boundary agrees with the model's flow directions."""
    inside = np.pad(mask, 1)
    y, x = np.nonzero(inside)
    center = ((y - y.mean()) ** 2 + (x - x.mean()) ** 2).argmin()
    field = np.zeros(inside.shape, np.float32)
    for _ in range(2 * sum(inside.shape)):
        field[y[center], x[center]] += 1
        field = cv2.blur(field, (3, 3), borderType=cv2.BORDER_CONSTANT) * inside
    direction = np.stack((field[y + 1, x] - field[y - 1, x], field[y, x + 1] - field[y, x - 1]))
    direction /= np.maximum(np.linalg.norm(direction, axis=0), 1e-12)
    return float(np.mean(np.sum((direction - network_flow[:, mask] / 5) ** 2, axis=0)))


class CrowdedDetector:
    def __init__(self, net, torch):
        self.net = net
        self.torch = torch
        self.ratio = float(net.diam_mean.item()) / 72
        self.lock = Lock()

    def __call__(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        with self.lock:
            fields = network_fields(self.net, self.torch, gray, self.ratio)
        if fields is None:
            return [], [CROWDED_WARNING, "The image has too little contrast to segment."]
        height, width = gray.shape
        native_masks = labels_from_fields(fields)
        # Smooth the boundary of each projected mask before measuring its contour.
        scale_y, scale_x = height / native_masks.shape[0], width / native_masks.shape[1]
        contours = []
        clipped = 0
        for label, region in enumerate(find_objects(native_masks), start=1):
            if region is None:
                continue
            ys, xs = region
            if min(xs.start, ys.start, native_masks.shape[1] - xs.stop, native_masks.shape[0] - ys.stop) < 1:
                clipped += 1
                continue
            mask = native_masks[region] == label
            if mask.sum() * scale_y * scale_x < 140 or mask_flow_error(mask, fields[:2, ys, xs]) > 0.4:
                continue
            binary = np.pad(mask.astype(np.float32), 1)
            projected = cv2.resize(binary, None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_LINEAR)
            projected = cv2.GaussianBlur(projected, (0, 0), 0.45 * scale_x, sigmaY=0.45 * scale_y)
            pieces, _ = cv2.findContours((projected >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE,
                                         offset=(round((xs.start - 1) * scale_x), round((ys.start - 1) * scale_y)))
            if not pieces:
                continue
            contour = max(pieces, key=cv2.contourArea)
            if cv2.contourArea(contour) >= 140 and min(cv2.minAreaRect(contour)[1]) >= 26:
                contours.append(contour)
        warnings = [CROWDED_WARNING]
        if clipped:
            warnings.append(f"Skipped {clipped} outline(s) cut off by the image edge.")
        if len(contours) > 150:
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:150]
            warnings.append("The 150 largest eligible outlines are shown. Use a closer photo to review smaller particles.")
        if not contours:
            warnings.append("The model found no complete outlines large enough to assess.")
        contours.sort(key=lambda contour: cv2.boundingRect(contour)[:2])
        return contours, warnings


def load_crowded_detector(root: Path = ROOT):
    weights = root / "models" / WEIGHTS_NAME
    if not weights.is_file():
        return None
    try:
        with weights.open("rb") as source:
            if file_digest(source, "md5").hexdigest() != WEIGHTS_MD5:
                raise ValueError("The weight file does not match the published ImageGrains checksum.")
        packages = root / "data" / "crowded-packages"
        if packages.is_dir() and str(packages) not in sys.path:
            sys.path.append(str(packages))
        import torch
        from cellpose.resnet_torch import CPnet

        torch.set_num_threads(min(4, torch.get_num_threads()))
        net = CPnet([2, 32, 64, 128, 256], 3, sz=3, mkldnn=False)
        net.load_model(str(weights), device=torch.device("cpu"))
        return CrowdedDetector(net.eval(), torch)
    except (ImportError, OSError, RuntimeError, ValueError):
        logging.getLogger(__name__).exception("Crowded-photo detection could not start")
        return None
