from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from backend.shapes import CLASSES
from train import train


class TrainingTests(TestCase):
    def test_minimum_specimen_count_supports_probability_calibration(self):
        groups = {
            label: {
                str(specimen): [(Path("unused.png"), [index + specimen / 25] * 7)]
                for specimen in range(10)
            }
            for index, label in enumerate(CLASSES)
        }
        with patch("train.collect", return_value=groups):
            model = train(Path("unused"), seed=42, augmentations=0, threshold=0.65)
        evaluation = model["evaluation"]
        self.assertEqual(evaluation["split_photo_counts"], {"train": 30, "validation": 10, "test": 10})
        self.assertEqual([sum(row) for row in evaluation["confusion_matrix"]], [2] * len(CLASSES))
        self.assertAlmostEqual(model["estimator"].predict_proba([[0.5] * 7])[0].sum(), 1)
