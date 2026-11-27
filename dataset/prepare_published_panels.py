"""Prepare panel-level training data from Li et al. (2025), Figure 1 (CC BY 4.0)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

# Each panel receives its own group; never split contours from one panel between folds.
X = ((21, 151), (177, 306), (332, 462), (489, 617), (644, 774), (800, 929))
Y = ((94, 225), (244, 375), (397, 525), (551, 682), (706, 835), (859, 989))
FOLDS = ("train", "train", "validation", "train", "test", "test")
LABELS = ("Angular", "Angular", "Unclassified", "Unclassified", "Rounded", "Rounded")
PUBLISHED_NAMES = ("Very angular", "Angular", "Subangular", "Subrounded", "Rounded", "Well rounded")
# Distractors / mixed panels are kept out of particle-level fitting.
OMIT = {(3, 6), (6, 3), (6, 6)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from backend.crowded import load_crowded_detector
    from backend.vision import analyze

    detector = load_crowded_detector()
    if detector is None:
        raise RuntimeError("Install the project's ImageGrains detector before preparing the panels.")
    with Image.open(args.figure) as source:
        figure = source.convert("RGB")
    width, height = figure.size
    if (width, height) != (2491, 2636):
        raise ValueError("Use the full-resolution Figure 1 PNG from the publisher.")
    panels = []
    for row, (y1, y2) in enumerate(Y, 1):
        for col, (x1, x2) in enumerate(X, 1):
            if (row, col) in OMIT:
                continue
            frame = figure.crop((round(x1 * width / 945), round(y1 * height / 1000),
                                 round(x2 * width / 945), round(y2 * height / 1000)))
            frame = frame.resize((880, 880), Image.Resampling.LANCZOS)
            image = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
            outlines = detector(image)
            particles, _, _, _ = analyze(image, contour_result=outlines)
            panels.append({"id": f"R{row}C{col}", "fold": FOLDS[row - 1], "label": LABELS[col - 1],
                           "published_label": PUBLISHED_NAMES[col - 1], "particles": particles})
            print(panels[-1]["id"], panels[-1]["published_label"], len(particles), flush=True)
    results = {"figure_sha256": hashlib.sha256(args.figure.read_bytes()).hexdigest(), "panels": panels}
    args.output.write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    main()
