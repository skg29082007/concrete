"""Load a locally trained artifact from the configured trusted project path."""
import logging
import os
from pathlib import Path

from .shapes import CLASSES, UNKNOWN
from .storage import ROOT
from .vision import FEATURES

MODEL_PATH = ROOT / "models" / "aggregate.joblib"
BALLAST_MODEL_PATH = ROOT / "models" / "ballast-outline.joblib"


def load_model():
    default_path = MODEL_PATH if MODEL_PATH.is_file() else BALLAST_MODEL_PATH
    path = Path(os.environ.get("AGGREGATE_MODEL", default_path))
    if not path.is_file():
        return None, {"available": False, "message": "No trained model is installed. Visual results use contour rules."}
    try:
        import joblib

        model = joblib.load(path)
        outline = model.get("scope") == "visual-outline"
        classes = {"Rounded", "Angular", UNKNOWN} if outline else set(CLASSES)
        if tuple(model["features"]) != FEATURES or set(model["estimator"].classes_) != classes:
            raise ValueError("Model feature schema or classes do not match this release.")
        if not 0 < model["threshold"] < 1:
            raise ValueError("Invalid model review threshold.")
        if outline:
            comparison = model["evaluation"]["app_comparison"]
            improved = comparison["correct_model"] > comparison["correct_rules"]
            reliable_recovery = (
                comparison["resolved_with_model"] > 0
                and comparison["resolved_correctly"] == comparison["resolved_with_model"]
            )
            if not (improved and reliable_recovery):
                return None, {
                    "available": False,
                    "message": "Ballast photo model evaluated. Automatic results use contour rules.",
                    "evaluation": model["evaluation"],
                }
        message = ("Ballast photo model loaded for uncertain outlines." if outline
                   else "Locally evaluated contour classifier loaded.")
        return model, {"available": True, "message": message, "evaluation": model["evaluation"]}
    except Exception:
        logging.getLogger(__name__).exception("Could not load aggregate model")
        return None, {"available": False, "message": "The model could not be loaded. Visual results use contour rules."}
