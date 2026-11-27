"""Train a visual fallback using labeled field specimens in HRSBallast v2."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from backend.vision import FEATURES, analyze, decode
from train import collect, split

ARCHIVE_SHA256 = "6d4ae1855fe76634293e2f36a15f006996ae19c5691bab82d2f580ef1fac1694"
DATASET_URL = "https://doi.org/10.17632/5txdfwdypb.2"
CLASS_FOLDERS = {"Angular": "angular", "Rounded": "rounded", "Unclassified": "intermediate"}
SOURCE_LABELS = {"A": "Angular", "B": "Unclassified", "C": "Rounded"}


def prepare_sample(data):
    """Isolate the rock from the pale specimen card and adjacent ruler."""
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((780, 780), Image.Resampling.LANCZOS)
    image = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    upper = gray[:round(0.83 * height), :round(0.995 * width)]
    threshold, _ = cv2.threshold(upper, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = np.uint8((gray < threshold) * 255)
    mask[round(0.83 * height):] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) > 0.025 * height * width]
    if not candidates:
        raise ValueError("Could not isolate the specimen.")
    rock = max(candidates, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(rock)
    if x < 3 or y < 3 or x + w > width - 3 or y + h >= round(0.83 * height):
        raise ValueError(f"Specimen or background component at the crop edge ({x}, {y}, {w}, {h}).")
    pad = round(0.15 * max(w, h))
    isolation = np.zeros_like(gray)
    cv2.drawContours(isolation, [rock], -1, 255, cv2.FILLED)
    specimen = image[y:y+h, x:x+w]
    matte = np.full((h + 2 * pad, w + 2 * pad, 3), 235, np.uint8)
    inner = matte[pad:pad+h, pad:pad+w]
    selected = isolation[y:y+h, x:x+w] != 0
    inner[selected] = specimen[selected]
    return matte


def prepare_photos(archive, output):
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("The archive is different from the published HRSBallast v2 photo archive.")
    skipped = {}
    with ZipFile(archive) as package:
        for member in sorted(package.namelist()):
            match = re.fullmatch(r"F([ABC])(\d+)\.jpe?g", Path(member).name, re.IGNORECASE)
            if match is None:
                continue
            family, number = match.groups()
            label = SOURCE_LABELS[family.upper()]
            specimen_id = f"F{family.upper()}{number}"
            try:
                photo = prepare_sample(package.read(member))
            except ValueError as error:
                skipped[specimen_id] = str(error)
                continue
            target = output / CLASS_FOLDERS[label] / f"{specimen_id}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(target), photo):
                raise OSError(f"Could not save {target}.")
    return skipped


def score_rows(rows, model=None):
    predictions = []
    for label, path, _ in rows:
        particles, _, _, _ = analyze(decode(path.read_bytes()), model=model)
        visual = particles[0]["visual"] if len(particles) == 1 else {"label": "Unclassified", "confidence": None}
        predictions.append((path.stem, label, visual["label"], visual["confidence"]))
    return predictions


def train_outline(photos, seed, skipped):
    folds, group_counts = split(collect(photos, CLASS_FOLDERS), seed)
    train_x = [row[2] for row in folds["train"]]
    train_y = [row[0] for row in folds["train"]]
    forest = RandomForestClassifier(n_estimators=240, min_samples_leaf=2, max_depth=6,
                                    class_weight="balanced", random_state=seed, n_jobs=1)
    estimator = CalibratedClassifierCV(forest, cv=3, method="sigmoid")
    estimator.fit(train_x, train_y)
    model = {"estimator": estimator, "features": FEATURES, "scope": "visual-outline"}

    baseline = score_rows(folds["validation"])
    best = (0, 0.65)
    for threshold in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        validation = score_rows(folds["validation"], {**model, "threshold": threshold})
        recovered = [(label, prediction) for (_, label, old, _), (_, _, prediction, _) in zip(baseline, validation, strict=True)
                     if old == "Unclassified" and prediction != old]
        if all(label == prediction for label, prediction in recovered):
            best = max(best, (len(recovered), threshold))
    model["threshold"] = best[1]

    test = folds["test"]
    labels = list(CLASS_FOLDERS)
    actual = [row[0] for row in test]
    predicted = estimator.predict([row[2] for row in test])
    stats = classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)

    def compact(row):
        return {"precision": row["precision"], "recall": row["recall"],
                "f1_score": row["f1-score"], "support": row["support"]}

    plain = score_rows(test)
    assisted = score_rows(test, model)
    comparison = []
    for (sample, answer, old, _), (_, _, new, confidence) in zip(plain, assisted, strict=True):
        comparison.append({"specimen": sample, "source_label": answer, "contour_rules": old,
                           "with_model": new, "confidence": confidence})
    resolved = [row for row in comparison if row["contour_rules"] == "Unclassified" and row["with_model"] != "Unclassified"]
    model["evaluation"] = {
        "dataset": {"name": "HRSBallast v2 field photographs", "url": DATASET_URL, "license": "CC BY 4.0",
                    "class_mapping": "FA = Angular, FB (semi-angular) = Unclassified, FC = Rounded"},
        "classes": labels,
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro": compact(stats["macro avg"]),
        "per_class": {label: compact(stats[label]) for label in labels},
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
        "split_specimen_counts": group_counts,
        "split_photo_counts": {name: len(rows) for name, rows in folds.items()},
        "seed": seed, "probability_threshold": model["threshold"], "skipped_photos": skipped,
        "app_comparison": {
            "total": len(comparison),
            "correct_rules": sum(row["contour_rules"] == row["source_label"] for row in comparison),
            "correct_model": sum(row["with_model"] == row["source_label"] for row in comparison),
            "resolved_with_model": len(resolved),
            "resolved_correctly": sum(row["with_model"] == row["source_label"] for row in resolved),
            "samples": comparison,
        },
    }
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--photos", type=Path, default=Path("data/ballast-photos"))
    parser.add_argument("--output", type=Path, default=Path("models/ballast-outline.joblib"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.photos.exists() and any(args.photos.iterdir()):
        parser.error("Provide an empty output directory for prepared photos.")
    skipped = prepare_photos(args.archive, args.photos)
    model = train_outline(args.photos, args.seed, skipped)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output, compress=3)
    report = json.dumps(model["evaluation"], indent=2)
    args.output.with_suffix(".json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
