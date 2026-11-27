"""OpenCV segmentation and measurements in a consistent image coordinate system."""
from io import BytesIO
from math import acos, degrees, pi, sqrt

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .shapes import COLORS, UNKNOWN, calibrate, classify, projected

MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 30_000_000
MAX_SIDE = 1800
BACKGROUND_WARNING = "Background or lighting is uneven. Check the detected boundaries before using the results."
FEATURES = ("circularity", "roundness", "solidity", "aspect_ratio", "corners",
            "angularity", "rectangularity")


def decode(data):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Upload a JPG, JPEG or PNG image.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Use an image with at most 30 megapixels.")
            if min(image.size) < 100:
                raise ValueError("Use an image at least 100 pixels wide and tall.")
            image = ImageOps.exif_transpose(image)
            image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            if "A" in image.getbands() or "transparency" in image.info:
                alpha = image.convert("RGBA")
                background = Image.new("RGBA", image.size, "white")
                image = Image.alpha_composite(background, alpha)
            return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError("This file could not be read as a complete JPEG or PNG.") from error


def jpeg(image):
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("The analysis image could not be encoded.")
    return buffer.tobytes()


def geometry(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    major, minor = sorted(cv2.minAreaRect(contour)[1], reverse=True)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    _, radius = cv2.minEnclosingCircle(contour)
    polygon = cv2.approxPolyDP(contour, 0.018 * perimeter, True).reshape(-1, 2)
    sharp = []
    for i, vertex in enumerate(polygon):
        previous = polygon[i - 1] - vertex
        following = polygon[(i + 1) % len(polygon)] - vertex
        norm = np.linalg.norm(previous) * np.linalg.norm(following)
        if norm:
            angle = degrees(acos(float(np.clip(np.dot(previous, following) / norm, -1, 1))))
            sharp.append(max(0, 115 - angle) / 115)
    return {
        "area_px2": round(area, 2),
        "perimeter_px": round(perimeter, 2),
        "diameter_px": round(sqrt(4 * area / pi), 2),
        "major_px": round(major, 2),
        "minor_px": round(minor, 2),
        "circularity": round(min(1, 4 * pi * area / perimeter**2), 4),
        "roundness": round(area / (pi * radius**2), 4),
        "solidity": round(area / hull_area, 4),
        "aspect_ratio": round(major / minor, 4),
        "corners": sum(value > 0 for value in sharp),
        "angularity": round(max(sharp, default=0), 4),
        "rectangularity": round(area / (major * minor), 4),
    }


def baseline(values):
    if values["aspect_ratio"] >= 1.75:
        return UNKNOWN, "Long projected outline. Measure length and thickness."
    if (values["circularity"] >= 0.73 and values["roundness"] >= 0.72
            and values["solidity"] >= 0.94 and values["angularity"] < 0.12):
        return "Rounded", "Compact outline with few pronounced corners."
    if values["angularity"] >= 0.13 or values["solidity"] < 0.90:
        return "Angular", "Pronounced corners or concavity in the projected outline."
    return UNKNOWN, "The outline does not clearly support a rounded or angular estimate."


def visual_result(values, issue, model):
    if issue:
        return {"label": UNKNOWN, "status": "Insufficient image evidence",
                "reason": issue, "prediction": None, "confidence": None}
    label, reason = baseline(values)
    result = {"label": label, "status": "Visual estimate" if label != UNKNOWN else "Needs review",
              "reason": reason, "prediction": None, "confidence": None}
    if model is None:
        return result
    outline = model.get("scope") == "visual-outline"
    if outline and (label != UNKNOWN or values["aspect_ratio"] >= 1.75):
        return result
    estimator = model["estimator"]
    scores = estimator.predict_proba([[values[name] for name in FEATURES]])[0]
    best = int(np.argmax(scores))
    prediction, confidence = str(estimator.classes_[best]), float(scores[best])
    result.update(prediction=prediction, confidence=confidence)
    if confidence < model["threshold"]:
        result.update(label=UNKNOWN, status="Needs review", reason="Model probability is below the review threshold.")
    elif outline and prediction == UNKNOWN:
        result.update(reason="The trained model found an intermediate outline.")
    elif prediction not in {"Rounded", "Angular"} or values["aspect_ratio"] >= 1.75:
        result.update(label=UNKNOWN, status="Needs review", reason="Dimensional evidence is needed for this particle.")
    else:
        result.update(label=prediction, status="Model estimate", reason="Classifier prediction from projected contour features.")
    return result


def reference_mask(image, reference):
    height, width = image.shape[:2]
    mark = np.zeros((height, width), np.uint8)
    if reference:
        points = [(round(x * width), round(y * height)) for x, y in reference["points"]]
        cv2.line(mark, *points, 255, max(18, int(min(width, height) * 0.018)), cv2.LINE_AA)
    return mark


def segment(image, reference=None):
    height, width = image.shape[:2]
    smooth = cv2.GaussianBlur(image, (5, 5), 0)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate((lab[:5].reshape(-1, 3), lab[-5:].reshape(-1, 3),
                             lab[:, :5].reshape(-1, 3), lab[:, -5:].reshape(-1, 3)))
    background = np.median(border, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    border_noise = float(np.percentile(np.linalg.norm(border - background, axis=1), 90))
    distances = np.clip(distance, 0, 255).astype(np.uint8)
    mark = reference_mask(image, reference)
    distances[mark > 0] = 0
    otsu, _ = cv2.threshold(distances, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    threshold = max(13, otsu * 0.83, 1.45 * border_noise)
    mask = (distances > threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask[mark > 0] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scale = width * height
    contours = [c for c in contours if cv2.contourArea(c) >= max(140, 0.00045 * scale)
                and min(cv2.minAreaRect(c)[1]) >= 10]
    contours.sort(key=lambda c: (cv2.boundingRect(c)[0], cv2.boundingRect(c)[1]))
    warnings = []
    if border_noise > 20 or np.count_nonzero(mask) / scale > 0.65:
        warnings.append(BACKGROUND_WARNING)
    if not contours:
        warnings.append("No clear particles were found. Use a plain contrasting background and move closer.")
    return contours, warnings


def analyze(image, reference=None, model=None, *, contour_result=None):
    height, width = image.shape[:2]
    mm_per_px = calibrate(reference, width, height)
    contours, warnings = segment(image, reference) if contour_result is None else contour_result
    if len(contours) > 150:
        raise ValueError("Too many candidate particles. Retake the photo with fewer, well-spaced particles.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Laplacian(gray, cv2.CV_32F)
    particles = []
    for number, contour in enumerate(contours, start=1):
        values = geometry(contour)
        x, y, w, h = cv2.boundingRect(contour)
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [contour - (x, y)], -1, 255, cv2.FILLED)
        region = cv2.erode(region, np.ones((5, 5), np.uint8))
        interior = edges[y:y+h, x:x+w][region > 0]
        issue = None
        if min(x, y, width - x - w, height - y - h) < 4:
            issue = "Particle touches the image edge. Retake with the full boundary in frame."
        elif values["minor_px"] < 26:
            issue = "Particle is too small for a reliable outline estimate."
        elif not interior.size or float(np.var(interior)) < 6:
            issue = "The particle shows very little image detail. Check focus and lighting."
        elif values["solidity"] < 0.76:
            issue = "Strongly concave contour. Check whether two particles are touching."
        particles.append(classify({
            "id": number, "geometry": values, "projection": projected(values, mm_per_px),
            "visual": visual_result(values, issue, model), "dimensions": None,
        }))
    return particles, contours, warnings, mm_per_px


def overlay(image, particles, contours, *, inside=False):
    result = image.copy()
    scale = max(0.6, min(image.shape[:2]) / 850)
    for particle, contour in zip(particles, contours, strict=True):
        included = particle.get("included", True)
        color = COLORS[particle["label"]] if included else "#685d55"
        bgr = tuple(int(color[i:i+2], 16) for i in (5, 3, 1))
        thickness = max(2, round(scale * 3))
        cv2.drawContours(result, [contour], -1, (255, 255, 255), thickness + 3, cv2.LINE_AA)
        cv2.drawContours(result, [contour], -1, bgr, thickness, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(contour)
        caption = str(particle["id"]) if included else f'{particle["id"]} X'
        size, _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        if inside:
            region = np.zeros((h + 2, w + 2), np.uint8)
            cv2.drawContours(region, [contour - (x - 1, y - 1)], -1, 255, cv2.FILLED)
            distance = cv2.distanceTransform(region, cv2.DIST_L2, cv2.DIST_MASK_3)
            _, _, _, (center_x, center_y) = cv2.minMaxLoc(distance)
            x += center_x - 1 - (size[0] + 12) // 2
            y += center_y - 1 + size[1] // 2
        else:
            y -= 7
        x = max(0, min(x, image.shape[1] - size[0] - 13))
        y = max(size[1] + 8, min(y, image.shape[0] - 6))
        cv2.rectangle(result, (x, y-size[1]-8), (x+size[0]+12, y+5), bgr, cv2.FILLED)
        cv2.putText(result, caption, (x+6, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return result
