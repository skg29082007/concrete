# Aggregate Lab

Aggregate Lab is a Windows-ready Concrete Technology application for coarse aggregate shape analysis. It uses React, FastAPI, OpenCV, NumPy, SQLite, and an optional scikit-learn model. Images, measurements, and reports stay on the computer running the application.

## Run on Windows

Install [Python 3.13 (64-bit)](https://www.python.org/downloads/windows/) and [Node.js 22.12 or later](https://nodejs.org/en/download). Open PowerShell in this project folder.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location frontend
npm.cmd install
npm.cmd run build
Set-Location ..
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [Aggregate Lab](http://127.0.0.1:8000/). Press Ctrl+C in PowerShell to stop it. For later launches, the last command is sufficient. You can also run `Start-AggregateLab.ps1` where local PowerShell scripts are allowed. To use a different local port, change the port in both the command and the browser URL.

If `py` is unavailable and `python --version` reports Python 3.13, substitute `python -m venv .venv`. If you are using pnpm, the frontend has a pinned lockfile. Run `pnpm install --frozen-lockfile` and `pnpm run build` inside `frontend`.

### Development

Run FastAPI from the project root using the same command as above with `--reload`. In another PowerShell window, run `npm.cmd run dev` from `frontend`. Open [Vite](http://localhost:5173/). Vite sends `/api` requests to FastAPI on port 8000. The REST API reference is available at [the local API docs](http://127.0.0.1:8000/docs).

## Try the sample

1. Open **Overview** and select **Try sample analysis**. The same OpenCV pipeline used for uploads processes the bundled synthetic tray. You should see five numbered boundaries and visual evidence for each.
2. In **Review particles**, open **Evidence for particle 1** to inspect outline measurements in pixels. Try **Exclude**, filter to **Excluded**, and use **Restore** to bring the particle back.
3. Use **PDF report**, **Excel**, and **CSV** to download the saved results. The PDF includes both images, the charts, evidence, and conclusions. Excel contains a summary and a filterable particle sheet.
4. Open **History** and reopen the analysis. The sample is labeled synthetic and its dimension form is unavailable because the illustrated specimens have no physical counterparts.

The example downloads show one detection excluded for demonstration. Available formats are [PDF](examples/aggregate-shape-demo.pdf), [Excel](examples/aggregate-shape-demo.xlsx), and [CSV](examples/aggregate-shape-demo.csv).

## Analyze a physical sample

- Select **New analysis** and choose a JPG, JPEG or PNG (up to 16 MB and 30 megapixels), or select **Open camera**. Stand over the specimen tray, use a matte contrasting surface and diffuse light, and leave a gap between every particle. Use **Retake** or **Change image** as needed.
- Direct camera capture requires a browser secure context. Loopback addresses such as `127.0.0.1` qualify. For a phone accessing another computer, an HTTPS origin with a valid certificate is needed for the live stream. The upload control can also use a photo taken with the phone's standard camera app. The default server accepts connections from the local machine only.
- Optionally add a short, thin calibration line of known length on a clear region of the photograph. Match the reference to the imaged measurement plane, mark both endpoints, and enter the length in millimeters. The application masks a narrow band around the line. Keep printed scales, rulers, shadows and other marks outside the particle area. Calibration provides projected area, perimeter, equivalent diameter, and bounding axes. A single scale cannot correct perspective or provide thickness.
- Select **Analyze image**. Compare the numbered outlines with the actual particles. Separate touching particles and retake the photo if any boundary covers more than one specimen. Turn the server back on to reopen prior analyses, which are stored in `data/analyses.sqlite3`.
- In **Review particles**, use **Exclude** on any false detection. Its outline keeps the same ID with an X marker. Use the **Excluded** filter to review or restore it. All evidence stays in the exports with its review status.
- Use **Enter dimensions** for a numbered physical specimen. Enter the longest dimension, intermediate width, smallest thickness, and actual passing/retained sieve fraction. A reviewed Rounded or Angular outline is optional. Saving updates the classification, charts, numbered image, and downloads. **Clear dimensions** restores the visual result.

## Crowded photographs

With the optional ImageGrains coarse-grain model installed, the app uses it automatically when the image border suggests the plain-background detector is unreliable. Open an older result and select **Reanalyze crowded photo** to create a new analysis from the saved image. Review the numbered visible boundaries and exclude overlaps or false detections. Physical length, width, thickness and sieve fraction still determine flakiness and elongation.

The local deployment uses the `IG2_coarse_grains.220425` weights published by [Mair et al., ImageGrains 2.0 models](https://zenodo.org/records/15728186), run with the Cellpose 3.1.1.2 network, PyTorch 2.8.0 on CPU, and OpenCV and SciPy mask processing. Store verified weights in `models/IG2_coarse_grains.220425`. The app discovers Cellpose packages installed in the Python environment or in `data/crowded-packages`. Install the optional runtime using the included Windows setup script and restart the app.

## IS 10262 mix-design documentation

The results page and PDF report show mix-design notes for the included detections. These notes support photo-based screening and help select what to verify before trial batching. The [IS 10262:2019 guide](docs/IS-10262-guide.md) explains the aggregate use cases, test requirements, and a Clause 5.3 example.

## Methods and interpretation

1. The image is oriented from EXIF and resized to at most 1,800 pixels per side. Segmentation compares each LAB color to the median image border, uses an adaptive threshold and morphological filtering, then extracts the exterior contours. Numbering goes left to right. Warned contours may represent lighting, focus, clipping, touching specimens, or other deviations from the capture setup.
2. Contour geometry includes area, perimeter, equivalent diameter, rotated bounding axes, circularity (4πA/P²), roundness (area divided by the minimum enclosing circle area), solidity (area divided by convex hull area), aspect ratio, corner count, corner sharpness and rectangularity. The untrained application uses explainable contour rules and can abstain. Confidence remains blank until a trained model makes a scored prediction. A model prediction and its confidence always refer to the photo, including after a manual dimensional edit.
3. The tool compares thickness and length to the printed limits from [IS 2386 (Part 1):1963, Table V with Amendments 2 and 3](https://law.resource.org/pub/in/bis/S03/is.2386.1.1963.pdf). Thickness strictly below the listed slot and length strictly above the listed opening trigger the respective flags. The 40/31.5 mm row uses 21.50 mm and 64.4 mm. Fractions without a published length opening show a partial result. Rounded and Angular are visual or operator-reviewed labels.
4. Charts use the count of included particles as the denominator and include an Unclassified group. A dimension check uses operator-entered measurements. A formal flakiness or elongation index requires physical sieving, gauges and sample masses. The standard's angularity number also uses its own laboratory procedure.

## Train and evaluate the model

A training pilot used the [HRSBallast field photographs](https://doi.org/10.17632/5txdfwdypb.2). Its held-out specimens showed zero correct recoveries of unclassified outlines, so normal analyses use the existing contour rules. See the [evaluation report](models/ballast-outline.json) and [dataset instructions](dataset/README.md).

To train a full model, use measured and labeled photographs in the [dataset layout](dataset/README.md). Each image must contain exactly one visible specimen. Group all pictures of an individual specimen in a single directory so its photos stay in the same split.

```powershell
.\.venv\Scripts\python.exe train.py --dataset dataset --output models/aggregate.joblib
```

The workflow resizes images, applies the shared contour feature extractor, and splits the specimen groups by class into roughly 60% training, 20% validation and 20% test groups. It rotates, flips, scales and adjusts lighting only in the training partition. The random forest learns the five labels from these contour descriptors. Sigmoid calibration uses the validation partition. The held-out test results include accuracy, per-class and macro precision/recall/F1, a confusion matrix, probability log loss, and coverage at the selected review threshold. These are visual-model metrics for the supplied dataset. Geometry and image quality guardrails still apply to the running application.

The trainer writes `models/aggregate.joblib` and `models/aggregate.json`, and prints the evaluation. Restart FastAPI to load the model and view its performance on **About**. When the visual score falls below the review threshold, or predicts a dimensional label, the result requests review and keeps the predicted class and score as evidence. To use an alternate trusted local model, set `AGGREGATE_MODEL` before starting the server. Load only joblib artifacts you trained or trust.

## Test

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest discover -v
```

The tests use temporary SQLite databases and synthetic fixtures. They exercise segmentation, calibration, gauge limits, blank scenes, image validation, concurrent dimension edits, reversible detection review on older saved analyses, and the three export formats. For a device check, open the camera, grant permission, capture a physical specimen, and open the resulting exports in a PDF reader and Excel.

## Project layout

```text
assets/                  Bundled synthetic demo photograph
backend/                 REST API, contour processing, checks, SQLite and exporters
dataset/                 Five-class folder layout and labeling instructions
examples/                Sample PDF, Excel and CSV downloads
frontend/                React source, Vite build and dependency declarations
models/                  Output location for model and evaluation
tests/                   API and engineering-rule tests
train.py                 Dataset preparation, training and evaluation
requirements.txt         Python runtime dependencies
requirements-test.txt    Additional test dependency
Start-AggregateLab.ps1   Windows launcher for the built application
```

### Demo image provenance

`assets/demo-aggregates.png` was created with the built-in ImageGen tool. Prompt:

> A photorealistic overhead materials-laboratory reference photograph. Exactly five distinct small cool gray and warm charcoal natural coarse aggregate gravel specimens, separated by wide clean gaps, laid out in one centered horizontal row at mid-height on a continuous plain light seafoam mint matte paper backdrop (#dbebe6). The specimens have varied realistic silhouettes: a rounded pebble, a sharply angular chunk, a flat broad chip, a long narrow stone and an irregular long chip. Keep all stones well away from frame edges and at similar apparent scale. Bright soft diffuse perpendicular lighting, very faint tight contact shadows only, sharp detailed mineral grain and facets, neutral documentary look. Landscape 3:2. Empty background above and below. No ruler, no markings, no text, no people, no additional objects.
