"""Evaluate a photo-level classifier without assigning a single label to its particles."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_published_shapes import LABELS, SOURCE_URL, comparison, metrics

FEATURES = ("circularity", "roundness", "solidity", "aspect_ratio", "angularity", "rectangularity")


def feature_vector(particles):
    particles = [p for p in particles if p.get("included", True)
                 and p["visual"]["status"] != "Insufficient image evidence"]
    if len(particles) < 5:
        return None
    return [median(p["geometry"][feature] for p in particles) for feature in FEATURES]


def evaluate(panels, model=None):
    predictions = []
    for panel in panels:
        particles = panel["particles"]
        counts = Counter(p["visual"]["label"] for p in particles)
        best = max(LABELS[:2], key=counts.__getitem__)
        label = best if counts[best] * 2 > len(particles) else "Unclassified"
        features = feature_vector(particles)
        if label == "Unclassified" and model and features:
            estimator = model["estimator"]
            scores = estimator.predict_proba([features])[0]
            winner = scores.argmax()
            if scores[winner] >= model["threshold"]:
                label = estimator.classes_[winner]
        predictions.append((panel["id"], panel["label"], label))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.panels.read_text(encoding="utf-8"))
    folds = {fold: [panel for panel in data["panels"] if panel["fold"] == fold]
             for fold in ("train", "validation", "test")}
    rows = [(feature_vector(panel["particles"]), panel["label"]) for panel in folds["train"]]
    features, labels = zip(*(row for row in rows if row[0] is not None))
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, random_state=42))
    estimator.fit(features, labels)

    validation_baseline = evaluate(folds["validation"])
    choice = None
    for threshold in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        model = {"estimator": estimator, "threshold": threshold}
        result = comparison(validation_baseline, evaluate(folds["validation"], model))
        if result["resolved_correctly"] == result["resolved_with_model"]:
            ranking = (result["resolved_correctly"], threshold)
            if choice is None or ranking > choice[0]:
                choice = (ranking, model, result)
    if choice is None:
        raise RuntimeError("No review threshold passed validation.")
    _, model, validation = choice
    base = evaluate(folds["test"])
    predictions = evaluate(folds["test"], model)
    evaluation = {
        **metrics([label for _, label, _ in predictions], [guess for _, _, guess in predictions]),
        "dataset": {"name": "Li et al., published aggregate photos (Figure 1)", "url": SOURCE_URL,
                    "license": "CC BY 4.0", "figure_sha256": data["figure_sha256"]},
        "scope": "One source, with whole photo panels held out by row. Only roundedness and angularity were evaluated.",
        "probability_threshold": model["threshold"],
        "split_photo_counts": {name: len(rows) for name, rows in folds.items()},
        "app_comparison": comparison(base, predictions),
        "validation_comparison": validation,
    }
    model.update(evaluation=evaluation, features=FEATURES, scope="sample-outline")
    joblib.dump(model, args.output, compress=3)
    args.output.with_suffix(".json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    for name in ("validation_comparison", "app_comparison"):
        print(name, {key: value for key, value in evaluation[name].items() if key != "samples"})


if __name__ == "__main__":
    main()
