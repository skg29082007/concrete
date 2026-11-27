"""Train and evaluate a five-class visual classifier from measured, labeled specimens."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss

from backend.shapes import CLASSES
from backend.vision import FEATURES, decode, geometry, segment

FOLDERS = dict(zip(CLASSES, ("rounded", "angular", "flaky", "elongated", "flaky_and_elongated")))
EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_GROUPS = 10
MAX_TRAIN_SIDE = 700


def prepare(data):
    image = decode(data)
    height, width = image.shape[:2]
    ratio = min(1, MAX_TRAIN_SIDE / max(height, width))
    if ratio < 1:
        image = cv2.resize(image, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
    return image


def features(image):
    contours, warnings = segment(image)
    if len(contours) != 1 or warnings:
        raise ValueError("Expected exactly one separated specimen against a uniform background.")
    contour = contours[0]
    x, y, width, height = cv2.boundingRect(contour)
    if min(x, y, image.shape[1] - x - width, image.shape[0] - y - height) < 5:
        raise ValueError("The specimen is clipped by the image edge.")
    measurements = geometry(contour)
    return [measurements[name] for name in FEATURES]


def collect(root, folders=FOLDERS):
    groups = {}
    known_files = {}
    for label, folder_name in folders.items():
        folder = root / folder_name
        samples = defaultdict(list)
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest in known_files:
                raise ValueError(f"Duplicate image in {path} and {known_files[digest]}. Keep each original file once.")
            try:
                vector = features(prepare(data))
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
            known_files[digest] = path
            relative = path.relative_to(folder)
            group = relative.parts[0] if len(relative.parts) > 1 else relative.stem
            samples[group].append((path, vector))
        if len(samples) < MIN_GROUPS:
            raise ValueError(f"{folder} has {len(samples)} independent specimen groups. Provide at least {MIN_GROUPS}.")
        groups[label] = samples
    return groups


def split(groups, seed):
    rng = random.Random(seed)
    partitions = {name: [] for name in ("train", "validation", "test")}
    counts = {name: {} for name in partitions}
    for label, by_specimen in groups.items():
        specimens = list(by_specimen)
        rng.shuffle(specimens)
        held = max(2, round(0.20 * len(specimens)))
        fold_groups = (specimens[2 * held:], specimens[:held], specimens[held:2 * held])
        for (name, rows), keys in zip(partitions.items(), fold_groups, strict=True):
            counts[name][label] = len(keys)
            for key in keys:
                rows.extend((label, path, vector) for path, vector in by_specimen[key])
    return partitions, counts


def augment(image, rng):
    height, width = image.shape[:2]
    bg = tuple(float(channel) for channel in np.median(
        np.concatenate((image[0], image[-1], image[:, 0], image[:, -1])), axis=0))
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-26, 26), rng.uniform(0.81, 1))
    variant = cv2.warpAffine(image, transform, (width, height), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    return np.clip(variant.astype(np.float32) * rng.uniform(0.84, 1.12)
                   + rng.uniform(-12, 12), 0, 255).astype(np.uint8)


def matrix(rows, augmentation_count, rng):
    vectors, categories = [], []
    for label, path, vector in rows:
        vectors.append(vector)
        categories.append(label)
        if augmentation_count == 0:
            continue
        image = prepare(path.read_bytes())
        for _ in range(augmentation_count):
            try:
                changed = features(augment(image, rng))
            except ValueError:
                continue
            vectors.append(changed)
            categories.append(label)
    return np.asarray(vectors), np.asarray(categories)


def train(root, seed, augmentations, threshold):
    folds, group_counts = split(collect(root), seed)
    rng = np.random.default_rng(seed)
    train_x, train_y = matrix(folds["train"], augmentations, rng)
    validation_x, validation_y = matrix(folds["validation"], 0, rng)
    test_x, test_y = matrix(folds["test"], 0, rng)
    forest = RandomForestClassifier(n_estimators=220, min_samples_leaf=2, class_weight="balanced",
                                    random_state=seed, n_jobs=1)
    forest.fit(train_x, train_y)
    # Each validation class has at least two groups, including at the minimum dataset size.
    calibrated = CalibratedClassifierCV(FrozenEstimator(forest), method="sigmoid", cv=2)
    calibrated.fit(validation_x, validation_y)
    scores = calibrated.predict_proba(test_x)
    predictions = calibrated.classes_[scores.argmax(axis=1)]
    performance = classification_report(test_y, predictions, labels=list(CLASSES),
                                        output_dict=True, zero_division=0)
    accepted = scores.max(axis=1) >= threshold

    def compact(row):
        return {"precision": row["precision"], "recall": row["recall"],
                "f1_score": row["f1-score"], "support": row["support"]}

    evaluation = {
        "classes": list(CLASSES), "accuracy": float(accuracy_score(test_y, predictions)),
        "macro": compact(performance["macro avg"]),
        "per_class": {label: compact(performance[label]) for label in CLASSES},
        "confusion_matrix": confusion_matrix(test_y, predictions, labels=list(CLASSES)).tolist(),
        "log_loss": float(log_loss(test_y, scores, labels=calibrated.classes_)),
        "probability_threshold": threshold, "coverage_at_threshold": float(accepted.mean()),
        "accuracy_at_threshold": float((predictions[accepted] == test_y[accepted]).mean()) if accepted.any() else None,
        "split_specimen_counts": group_counts,
        "split_photo_counts": {name: len(rows) for name, rows in folds.items()},
        "augmented_training_photos": len(train_y) - len(folds["train"]),
        "seed": seed,
    }
    return {"estimator": calibrated, "features": FEATURES, "threshold": threshold, "evaluation": evaluation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("models/aggregate.joblib"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augmentations", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.65)
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or args.augmentations < 0 or args.seed < 0:
        parser.error("Use a threshold between 0 and 1 and nonnegative seed and augmentation counts.")
    if args.output.suffix != ".joblib":
        parser.error("Use a .joblib extension for the model output.")
    try:
        model = train(args.dataset, args.seed, args.augmentations, args.threshold)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Training stopped: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".joblib", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        joblib.dump(model, staging)
        staging.replace(args.output)
    finally:
        staging.unlink(missing_ok=True)
    metrics = json.dumps(model["evaluation"], indent=2)
    args.output.with_suffix(".json").write_text(metrics + "\n", encoding="utf-8")
    print(metrics)
    print(f"Saved {args.output} and {args.output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
