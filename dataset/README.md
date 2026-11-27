# Labeled aggregate dataset

The empty class directories show the required layout. Populate them with real laboratory photographs.

```text
dataset/
  rounded/
    rounded-01/
      top.jpg
      other_top_angle.jpg
  angular/
  flaky/
  elongated/
  flaky_and_elongated/
```

Use one directory per physical specimen if several images show it. A flat class folder is also supported when each file depicts a different physical specimen. Keep each specimen in one class and use the same ID for all views of it. Use one clear, fully visible particle per image on a plain contrasting background. Frame each for a consistent top-down view.

Use measured dimensions and the physically determined sieve fraction for the three dimensional classes. Assign Rounded or Angular by visual review only after the dimensional checks rule out the other categories. Record the specimen ID, source, dimensions, sieve fraction and labeling procedure in your own lab record. Leave ambiguous or out-of-scope specimens out of this five-class training set.

The starter requires at least ten distinct specimen groups per class to produce a train, validation and test partition. A larger, more varied set is needed to assess real generalization. The generated demo image in the application has no physical measurements and belongs outside these folders.

## HRSBallast photograph pilot

Download **SamplePhotos.zip** from [HRSBallast v2, Broekman, Van Niekerk and Gräbe](https://doi.org/10.17632/5txdfwdypb.2), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pilot uses the photographed field specimens FA1–FA15 (angular), FB1–FB15 (semi-angular, treated as the review class), and FC1–FC15 (rounded). It isolates the photographed stones from the ruler and background, then splits the specimen IDs before fitting and evaluation. It uses the source’s outline categories and supplies no IS 2386 dimensional labels.

```powershell
.\.venv\Scripts\python.exe train_ballast.py .\SamplePhotos.zip
```

The 44 usable photos were split into 26 training, 9 validation and 9 test specimens. The model recovered zero classified outlines on the test split. The application retains the trained pilot and its evaluation. It only enables an outline model automatically when the held-out app comparison reports positive recovery with no incorrect recovered labels.

The model and evaluation are in `models/ballast-outline.joblib` and `models/ballast-outline.json`. The raw dataset is available from the linked publisher.

## Published-photo training evaluation

The November 27, 2026 experiment used 33 cropped panels from [Li et al., Figure 1](https://doi.org/10.3390/s25134084) and 44 isolated [HRSBallast v2 photographs](https://doi.org/10.17632/5txdfwdypb.2). Both sources are CC BY 4.0. The Li figure covers six published degrees of roundness. The experiment maps very angular and angular to Angular, rounded and well rounded to Rounded, and subangular and subrounded to Unclassified for review. The figure labels whole panels, so using them for individual outlines gives weak training labels. The preparation script crops and resizes the panels, omits three panels with distractors or mixed material, and extracts boundaries with the existing ImageGrains detector.

| Candidate | Held-out comparison with current rules | Deployment |
| --- | --- | --- |
| Outline fallback | 7 of 19 correct versus 6 of 19. It correctly resolved one previously inconclusive stockpile photo and incorrectly called a rounded ballast specimen angular. | Evaluation only |
| Whole-photo model | 5 of 10 correct for both the model and the current rules. | Evaluation only |

Outline fallback used 629 eligible outlines from 18 stockpile panels and 26 ballast specimens to fit the model. Threshold selection used 5 separate panels and 9 other ballast specimens. Test groups contained 10 previously withheld panels and 9 previously withheld specimens. This is a small, limited-source evaluation. The whole-photo model used the same panel-only split for its separate comparison. Reports and candidate weights are under [models](../models/). The app does not load either candidate by default.

Reproduce the experiment on a machine with the ImageGrains detector installed. Start from the project root. Download the publisher's [full-resolution Figure 1 PNG](https://mdpi-res.com/sensors/sensors-25-04084/article_deploy/html/images/sensors-25-04084-g001.png) and [HRSBallast SamplePhotos.zip](https://doi.org/10.17632/5txdfwdypb.2), placing both in the project root. The photo preparation directory must be empty.

```powershell
.\.venv\Scripts\python.exe train_ballast.py .\SamplePhotos.zip --photos .\data\published-ballast --output .\data\published-ballast-pilot.joblib
.\.venv\Scripts\python.exe .\dataset\prepare_published_panels.py . .\sensors-25-04084-g001.png .\data\published-panels.json
.\.venv\Scripts\python.exe .\dataset\train_published_shapes.py . .\data\published-ballast .\data\published-panels.json .\models\published-outline.joblib
.\.venv\Scripts\python.exe .\dataset\train_sample_shapes.py .\data\published-panels.json .\models\published-sample.joblib
```

These photo sources supply visual roundness labels. For flaky, elongated, and combined labels, use photographs linked to measured thickness and length and physically determined sieve fractions. A marked scale in the photo continues to supply projected sizes in millimetres. The laboratory indices use physical gauge tests and mass under [IS 2386 (Part 1)](https://law.resource.org/pub/in/bis/S03/is.2386.1.1963.pdf).
