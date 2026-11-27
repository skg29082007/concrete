"""Train and evaluate an outline fallback on two published photo sources."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LABELS = ("Angular", "Rounded", "Unclassified")
SOURCE_URL = "https://doi.org/10.3390/s25134084"
SEED = 42


def metrics(actual, predicted):
    scores = classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0)
    for row in (*[scores[label] for label in LABELS], scores["macro avg"]):
        row["f1_score"] = row.pop("f1-score")
    return {
        "classes": list(LABELS), "accuracy": float(accuracy_score(actual, predicted)),
        "macro": scores["macro avg"], "per_class": {label: scores[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
    }


def inspect(records, model=None):
    comparison = []
    for record in records:
        particles = record["particles"]
        predictions = [p["visual"]["label"] for p in particles]
        if model:
            indices = [i for i, p in enumerate(particles) if predictions[i] == "Unclassified"
                       and p["visual"]["status"] != "Insufficient image evidence"
                       and p["geometry"]["aspect_ratio"] < 1.75]
            if indices:
                features = [[particles[i]["geometry"][name] for name in model["features"]] for i in indices]
                scores = model["estimator"].predict_proba(features)
                for i, row in zip(indices, scores, strict=True):
                    best = int(row.argmax())
                    if row[best] >= model["threshold"]:
                        predictions[i] = model["estimator"].classes_[best]
        counts = Counter(predictions)
        leading = max(LABELS[:2], key=counts.__getitem__)
        answer = leading if counts[leading] * 2 > len(predictions) else "Unclassified"
        comparison.append((record["id"], record["label"], answer))
    return comparison


def comparison(baseline, assisted):
    samples = [{"sample": key, "source_label": expected, "contour_rules": plain, "with_model": predicted}
               for (key, expected, plain), (_, _, predicted) in zip(baseline, assisted, strict=True)]
    changed = [row for row in samples if row["contour_rules"] != row["with_model"]]
    good = sum(row["with_model"] == row["source_label"] for row in changed)
    return {
        "total": len(samples),
        "correct_rules": sum(row["contour_rules"] == row["source_label"] for row in samples),
        "correct_model": sum(row["with_model"] == row["source_label"] for row in samples),
        "resolved_with_model": len(changed), "resolved_correctly": good, "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("photos", type=Path, help="HRSBallast photographs prepared with train_ballast.py.")
    parser.add_argument("panels", type=Path, help="Feature records from prepare_published_panels.py.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from backend.vision import FEATURES, analyze, decode
    from train import collect, split
    from train_ballast import CLASS_FOLDERS, DATASET_URL

    panel_data = json.loads(args.panels.read_text(encoding="utf-8"))
    ballast_split, _ = split(collect(args.photos, CLASS_FOLDERS), SEED)
    ballast = {part: [{"id": file.stem, "label": label, "particles": analyze(decode(file.read_bytes()))[0]}
                      for label, file, _ in rows] for part, rows in ballast_split.items()}
    panels = {part: [panel for panel in panel_data["panels"] if panel["fold"] == part] for part in ballast}

    matrix, labels, weights = [], [], []
    for record in panels["train"] + ballast["train"]:
        accepted = [p for p in record["particles"] if p["visual"]["status"] != "Insufficient image evidence"]
        for particle in accepted:
            matrix.append([particle["geometry"][name] for name in FEATURES])
            labels.append(record["label"])
            # Panes with many detections get the same total weight as isolated specimens.
            weights.append(1 / len(accepted))
    validation = panels["validation"] + ballast["validation"]
    validation_rules = inspect(validation)
    estimators = (
        make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", random_state=SEED)),
        make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=SEED)),
        RandomForestClassifier(n_estimators=180, min_samples_leaf=6, max_depth=6, random_state=SEED, n_jobs=1),
        ExtraTreesClassifier(n_estimators=180, min_samples_leaf=6, max_depth=6, random_state=SEED, n_jobs=1),
    )
    winner, best = None, None
    for estimator in estimators:
        if hasattr(estimator, "steps"):
            estimator.fit(matrix, labels, **{estimator.steps[-1][0] + "__sample_weight": np.asarray(weights)})
        else:
            estimator.fit(matrix, labels, sample_weight=weights)
        model = {"estimator": estimator, "features": FEATURES, "scope": "visual-outline"}
        for threshold in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
            candidate = {**model, "threshold": threshold}
            prediction = inspect(validation, candidate)
            score = comparison(validation_rules, prediction)
            errors = score["resolved_with_model"] - score["resolved_correctly"]
            ranking = (-errors, score["correct_model"], threshold)
            if best is None or ranking > best:
                winner, best = candidate, ranking
    evaluations = {}
    for name, records in (("held_out_panels", panels["test"]), ("held_out_ballast", ballast["test"])):
        plain = inspect(records)
        assisted = inspect(records, winner)
        evaluations[name] = comparison(plain, assisted)
    test_records = panels["test"] + ballast["test"]
    actual = [record["label"] for record in test_records]
    base = inspect(test_records)
    result = inspect(test_records, winner)
    winner["evaluation"] = {
        **metrics(actual, [value for _, _, value in result]),
        "dataset": {"name": "Li et al. Figure 1 and HRSBallast v2", "url": SOURCE_URL, "license": "CC BY 4.0",
                    "secondary_url": DATASET_URL, "figure_sha256": panel_data["figure_sha256"]},
        "probability_threshold": winner["threshold"],
        "split": {name: {"panels": len(panels[name]), "ballast_photos": len(ballast[name])} for name in ballast},
        "training_outlines": len(matrix),
        "scope": ("Stockpile reference labels apply to the full photo and are weak labels for individual outlines. "
                  "The held-out panel comparison scores the whole image. Ballast photographs are scored by specimen. "
                  "The test includes no physical dimensional labels or independently collected lab verification."),
        "app_comparison": comparison(base, result),
        **evaluations,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(winner, args.output, compress=3)
    args.output.with_suffix(".json").write_text(json.dumps(winner["evaluation"], indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in winner["evaluation"].items() if key not in
                     ("app_comparison", "held_out_panels", "held_out_ballast", "per_class", "confusion_matrix")}, indent=2))
    for name in ("app_comparison", *evaluations):
        print(name, {key: value for key, value in winner["evaluation"][name].items() if key != "samples"})


if __name__ == "__main__":
    main()
