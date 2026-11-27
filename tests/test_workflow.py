import csv
import io
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from backend.main import app
from backend.vision import BACKGROUND_WARNING
from backend.shapes import FRACTIONS, UNKNOWN, classify
from backend.storage import transaction


def verify(dimensions):
    return classify({
        "dimensions": dimensions,
        "visual": {"label": "Rounded", "status": "Visual estimate"},
    })


def scene():
    background = np.full((480, 720, 3), (233, 243, 235), np.uint8)
    mask = np.zeros(background.shape[:2], np.uint8)
    cv2.ellipse(mask, (175, 230), (83, 76), 0, 0, 360, 255, -1)
    cv2.fillPoly(mask, [np.array([(377, 278), (441, 139), (567, 169), (615, 226), (570, 320)])], 255)
    interior = np.random.default_rng(7).integers(63, 121, mask.shape, dtype=np.uint8)
    background[mask > 0] = interior[mask > 0, None]
    cv2.line(background, (60, 410), (260, 410), (30, 30, 30), 4)
    return cv2.imencode(".png", background)[1].tobytes()


class DimensionTests(unittest.TestCase):
    def test_amended_table_and_strict_limits(self):
        self.assertEqual(FRACTIONS["40/31.5"], (21.50, 64.4))
        dims = {"fraction": "40/31.5", "length_mm": 64.4, "width_mm": 32, "thickness_mm": 21.50}
        self.assertEqual(verify(dims)["label"], "Rounded")
        self.assertEqual(verify({**dims, "thickness_mm": 19})["label"], "Flaky")
        self.assertEqual(verify({**dims, "length_mm": 65})["label"], "Elongated")
        self.assertEqual(verify({**dims, "length_mm": 65, "thickness_mm": 19})["label"], "Flaky and Elongated")

    def test_unlisted_length_gauge_is_partial(self):
        particle = verify({"fraction": "63/50", "length_mm": 100, "width_mm": 55, "thickness_mm": 20})
        self.assertEqual(particle["label"], UNKNOWN)
        self.assertTrue(particle["check"]["flaky"])
        self.assertIsNone(particle["check"]["elongated"])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        storage = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "AGGREGATE_DB": str(storage / "workflow.sqlite3"),
            "AGGREGATE_MODEL": str(storage / "missing.joblib"),
        }))
        self.enterContext(patch("backend.main.load_crowded_detector", return_value=None))
        self.client = self.enterContext(TestClient(app))

    def test_upload_calibrate_verify_persist_and_export(self):
        response = self.client.post("/api/analyses", files={"file": ("test.png", scene(), "image/png")},
                                    data={"reference": json.dumps({
                                        "points": [[60 / 720, 410 / 480], [260 / 720, 410 / 480]], "length_mm": 50,
                                    })})
        self.assertEqual(response.status_code, 201, response.text)
        record = response.json()
        self.assertEqual(len(record["particles"]), 2)
        self.assertAlmostEqual(record["mm_per_px"], 0.25)
        summary = record["sample_summary"]
        self.assertEqual(summary["classification"], "Mixed shapes")
        self.assertEqual(summary["sizes"]["count"], 2)
        self.assertEqual(sum(band["count"] for band in summary["sizes"]["bands"]), 2)
        self.assertEqual(record["particles"][0]["label"], "Rounded")
        self.assertIsNone(record["particles"][0]["visual"]["confidence"])
        for p in record["particles"]:
            self.assertAlmostEqual(p["projection"]["major_mm"], p["geometry"]["major_px"] * 0.25, places=3)
        api = f'/api/analyses/{record["id"]}'
        change = {"fraction": "20/16", "length_mm": 37, "width_mm": 18, "thickness_mm": 8}
        endpoint = api + "/particles/1/dimensions"
        self.assertEqual(self.client.put(endpoint, json={**change, "width_mm": 4}).status_code, 422)
        previous_overlay = self.client.get(api + "/image/overlay").content
        changed = self.client.put(endpoint, json=change)
        self.assertEqual(changed.status_code, 200, changed.text)
        self.assertEqual(changed.json()["particles"][0]["label"], "Flaky and Elongated")
        self.assertIn("Flaky and Elongated", {note["label"] for note in changed.json()["mix_design"]["notes"]})
        guide = self.client.get("/api/mix-design-guide")
        self.assertEqual(guide.status_code, 200)
        self.assertIn("Clause 5.3", guide.text)
        self.assertNotEqual(previous_overlay, self.client.get(api + "/image/overlay").content)
        self.assertEqual(self.client.get(api).json(), changed.json())
        self.assertEqual(self.client.get("/api/analyses").json()["items"][0]["total"], 2)
        self.assertEqual(self.client.get(api + "/image/original").headers["content-type"], "image/jpeg")

        pdf = self.client.get(api + "/export/pdf")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        rows = list(csv.DictReader(io.StringIO(self.client.get(api + "/export/csv").content.decode("utf-8-sig"))))
        self.assertEqual(rows[0]["Classification"], "Flaky and Elongated")
        self.assertEqual(rows[0]["Measured thickness (mm)"], "8.0")
        sheet = load_workbook(io.BytesIO(self.client.get(api + "/export/xlsx").content), read_only=True)
        self.assertEqual(sheet.sheetnames, ["Summary", "Particles"])
        self.assertEqual(sheet["Particles"]["B2"].value, "Flaky and Elongated")
        sheet.close()
        sample_csv = self.client.get(api + "/export/csv?summary=true").content.decode("utf-8-sig")
        self.assertIn("Sample classification,Mixed shapes", sample_csv)
        self.assertIn("Projected size band,Count", sample_csv)
        self.assertNotIn("Particle ID", sample_csv)
        sample_xlsx = self.client.get(api + "/export/xlsx?summary=true")
        with io.BytesIO(sample_xlsx.content) as workbook_data:
            workbook = load_workbook(workbook_data, read_only=True)
            self.assertEqual(workbook.sheetnames, ["Summary"])
            workbook.close()
        self.assertTrue(self.client.get(api + "/export/pdf?summary=true").content.startswith(b"%PDF"))
        self.assertEqual(self.client.delete(endpoint).json()["particles"][0]["label"], "Rounded")

    def test_demo_and_zero_particles_are_exportable(self):
        demo = self.client.post("/api/demo")
        self.assertEqual(demo.status_code, 201)
        demo = demo.json()
        self.assertTrue(demo["is_demo"])
        self.assertEqual(len(demo["particles"]), 5)
        demo_api = f'/api/analyses/{demo["id"]}'
        self.assertEqual(self.client.put(demo_api + "/particles/1/dimensions", json={
            "fraction": "20/16", "length_mm": 37, "width_mm": 18, "thickness_mm": 8,
        }).status_code, 422)
        self.assertEqual(self.client.get(demo_api + "/export/pdf").status_code, 200)
        blank = cv2.imencode(".jpg", np.full((320, 420, 3), 200, np.uint8))[1].tobytes()
        analysis = self.client.post("/api/analyses", files={"file": ("blank.jpg", blank, "image/jpeg")}).json()
        self.assertEqual(analysis["particles"], [])
        self.assertTrue(analysis["warnings"])
        self.assertEqual(analysis["sample_summary"]["classification"], "No clear aggregate detected")
        self.assertIsNone(analysis["sample_summary"]["sizes"])
        self.assertEqual(self.client.get(f'/api/analyses/{analysis["id"]}/export/pdf').status_code, 200)

    def test_crowded_detector_reanalyzes_a_saved_image_without_overwriting_it(self):
        response = self.client.post("/api/analyses", files={"file": ("sample.png", scene())})
        self.assertEqual(response.status_code, 201)
        previous = response.json()
        self.assertIsNone(previous["sample_summary"]["sizes"])
        url = f'/api/analyses/{previous["id"]}'
        self.assertEqual(self.client.post(url + "/crowded").status_code, 503)
        grain = np.array([[[200, 120]], [[320, 150]], [[290, 250]], [[190, 230]]], np.int32)
        detector = lambda image: ([grain], ["Crowded-photo test outlines."])
        with patch.object(app.state, "crowded", detector):
            updated = self.client.post(url + "/crowded")
            self.assertTrue(self.client.get("/api/config").json()["crowded_detection"])
        self.assertEqual(updated.status_code, 201, updated.text)
        result = updated.json()
        self.assertEqual(result["segmentation_method"], "crowded")
        self.assertEqual(len(result["particles"]), 1)
        self.assertNotEqual(result["id"], previous["id"])
        self.assertEqual(self.client.get(url).json(), previous)
        with patch.object(app.state, "crowded", detector), patch(
            "backend.main.segment", return_value=([], [BACKGROUND_WARNING])
        ):
            automatic = self.client.post("/api/analyses", files={"file": ("busy.png", scene())})
        self.assertEqual(automatic.status_code, 201)
        self.assertEqual(automatic.json()["segmentation_method"], "crowded")

    def test_invalid_files_and_calibration(self):
        self.assertEqual(self.client.post("/api/analyses", files={"file": ("bad.png", b"not an image")}).status_code, 422)
        self.assertEqual(self.client.post("/api/analyses", files={"file": ("scene.png", scene())},
                                         data={"reference": '{"points":[[0,0],[0,0]],"length_mm":10}'}).status_code, 422)

    def test_review_is_reversible_for_existing_analyses_and_updates_exports(self):
        record = self.client.post("/api/analyses", files={"file": ("scene.png", scene())}).json()
        analysis_id = record["id"]
        api = f"/api/analyses/{analysis_id}"
        with transaction(write=True) as db:
            payload = json.loads(db.execute("SELECT payload FROM analyses WHERE id = ?", (analysis_id,)).fetchone()["payload"])
            payload.pop("included_count")
            db.execute("UPDATE analyses SET payload = ? WHERE id = ?", (json.dumps(payload), analysis_id))
        self.assertEqual(self.client.get("/api/analyses").json()["items"][0]["included_count"], 2)

        first = api + "/particles/1"
        dimensions = {"fraction": "20/16", "length_mm": 37, "width_mm": 18, "thickness_mm": 8}
        self.assertEqual(self.client.put(first + "/dimensions", json=dimensions).status_code, 200)
        before = self.client.get(api + "/image/overlay").content
        self.assertEqual(self.client.put(first + "/inclusion", json={"included": "false"}).status_code, 422)
        result = self.client.put(first + "/inclusion", json={"included": False})
        self.assertEqual(result.status_code, 200, result.text)
        reviewed = result.json()
        self.assertEqual(reviewed["included_count"], 1)
        self.assertNotIn("Flaky and Elongated", {note["label"] for note in reviewed["mix_design"]["notes"]})
        self.assertEqual([p["id"] for p in reviewed["particles"]], [1, 2])
        self.assertEqual(reviewed["particles"][0]["dimensions"]["thickness_mm"], 8)
        self.assertEqual([(item["count"], item["percentage"]) for item in reviewed["distribution"] if item["count"]],
                         [(1, 100)])
        self.assertNotEqual(before, self.client.get(api + "/image/overlay").content)
        self.assertEqual(self.client.get(api).json(), reviewed)
        summary = self.client.get("/api/analyses").json()["items"][0]
        self.assertEqual((summary["total"], summary["included_count"]), (2, 1))

        rows = list(csv.DictReader(io.StringIO(self.client.get(api + "/export/csv").content.decode("utf-8-sig"))))
        self.assertEqual([row["Review status"] for row in rows], ["Excluded", "Included"])
        with io.BytesIO(self.client.get(api + "/export/xlsx").content) as data:
            workbook = load_workbook(data, read_only=True)
            self.assertEqual(workbook["Summary"]["B6"].value, 1)
            self.assertEqual(list(workbook["Particles"].values)[1][-1], "Excluded")
            workbook.close()
        self.assertEqual(self.client.get(api + "/export/pdf").status_code, 200)
        empty = self.client.put(api + "/particles/2/inclusion", json={"included": False}).json()
        self.assertEqual(empty["included_count"], 0)
        self.assertTrue(all(item["percentage"] == 0 for item in empty["distribution"]))
        self.assertEqual(self.client.get(api + "/export/pdf").status_code, 200)
        restored = self.client.put(first + "/inclusion", json={"included": True}).json()
        self.assertEqual(restored["included_count"], 1)
        self.assertEqual(restored["particles"][0]["label"], "Flaky and Elongated")

    def test_concurrent_edits_keep_both_particles(self):
        record = self.client.post("/api/analyses", files={"file": ("scene.png", scene())}).json()
        api = f'/api/analyses/{record["id"]}'
        change = {"fraction": "20/16", "length_mm": 37, "width_mm": 18, "thickness_mm": 8}

        def edit(particle_id):
            return self.client.put(f"{api}/particles/{particle_id}/dimensions", json=change).status_code

        with ThreadPoolExecutor(max_workers=2) as workers:
            self.assertEqual(list(workers.map(edit, [1, 2])), [200, 200])
        final = self.client.get(api).json()
        self.assertEqual([p["label"] for p in final["particles"][:2]], ["Flaky and Elongated"] * 2)


if __name__ == "__main__":
    unittest.main()
