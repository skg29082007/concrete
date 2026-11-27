"""Particle categories and the amended IS 2386 (Part 1):1963 Table V."""
from collections import Counter
from math import hypot
from statistics import median

CLASSES = ("Rounded", "Angular", "Flaky", "Elongated", "Flaky and Elongated")
UNKNOWN = "Unclassified"
COLORS = dict(zip((*CLASSES, UNKNOWN), (
    "#168474", "#3a62a8", "#9a5e19", "#7352aa", "#b04762", "#64746f"
)))
# Use the printed gauge openings, including Amendments 2 and 3.
FRACTIONS = {
    "63/50": (33.90, None),
    "50/40": (27.00, 81.0),
    "40/31.5": (21.50, 64.4),
    "31.5/25": (16.95, None),
    "25/20": (13.50, 40.5),
    "20/16": (10.80, 32.4),
    "16/12.5": (8.55, 25.6),
    "12.5/10": (6.75, 20.2),
    "10/6.3": (4.89, 14.7),
}


def projected(geometry, mm_per_px):
    if mm_per_px is None:
        return None
    return {
        "area_mm2": round(geometry["area_px2"] * mm_per_px**2, 3),
        **{
            f"{key}_mm": round(geometry[f"{key}_px"] * mm_per_px, 3)
            for key in ("perimeter", "diameter", "major", "minor")
        },
    }


def calibrate(reference, width, height):
    if reference is None:
        return None
    (x1, y1), (x2, y2) = reference["points"]
    distance = hypot((x2 - x1) * width, (y2 - y1) * height)
    if distance < 20:
        raise ValueError("Choose calibration points at least 20 image pixels apart.")
    return reference["length_mm"] / distance


def classify(particle):
    """Retain the visual result and add evidence from an operator's measurements."""
    visual = particle["visual"]
    label = visual["label"]
    status = visual["status"]
    dimensions = particle.get("dimensions")
    check = None
    if dimensions:
        thickness_limit, length_limit = FRACTIONS[dimensions["fraction"]]
        flaky = dimensions["thickness_mm"] < thickness_limit
        elongated = None if length_limit is None else dimensions["length_mm"] > length_limit
        check = {
            "flaky": flaky, "elongated": elongated,
            "thickness_limit_mm": thickness_limit, "length_limit_mm": length_limit,
        }
        if elongated is None:
            label, status = UNKNOWN, "Partial dimensional check"
        elif flaky or elongated:
            label = "Flaky and Elongated" if flaky and elongated else (
                "Flaky" if flaky else "Elongated"
            )
            status = "Dimensions checked"
        else:
            label = dimensions.get("reviewed_outline") or label
            if dimensions.get("reviewed_outline"):
                status = "Outline reviewed and dimensions checked"
            elif label != UNKNOWN:
                status = "Visual estimate and dimensions checked"
            else:
                status = "Dimensions checked, outline uncertain"
    particle.update(label=label, status=status, check=check)
    return particle


def included_particles(particles):
    return [particle for particle in particles if particle.get("included", True)]


def distribution(particles):
    total = len(particles)
    counts = Counter(particle["label"] for particle in particles)
    return [
        {
            "label": label, "count": counts[label], "color": COLORS[label],
            "percentage": round(100 * counts[label] / total, 2) if total else 0,
        }
        for label in (*CLASSES, UNKNOWN)
    ]


def sample_summary(record):
    """Summarize all included outlines, keeping uncertain ones in the denominator."""
    particles = included_particles(record["particles"])
    total = len(particles)
    items = record["distribution"]
    unknown = next(item["count"] for item in items if item["label"] == UNKNOWN)
    leading = max((item for item in items if item["label"] != UNKNOWN),
                  key=lambda item: item["count"])
    if not total:
        classification = "No clear aggregate detected"
    elif leading["count"] * 2 > total:
        classification = "Predominantly " + leading["label"].lower()
    elif unknown and (leading["count"] + unknown) * 2 > total:
        classification = "Inconclusive shape"
    else:
        classification = "Mixed shapes"

    sizes = None
    projections = [p["projection"] for p in particles
                   if p.get("projection") and p["visual"]["status"] != "Insufficient image evidence"]
    if projections:
        lengths = [p["major_mm"] for p in projections]
        bands = ((0, 10, "Under 10 mm"), (10, 20, "10 to under 20 mm"),
                 (20, 40, "20 to under 40 mm"), (40, float("inf"), "40 mm and over"))
        sizes = {
            "count": len(lengths),
            "minimum_mm": min(lengths),
            "median_mm": median(lengths),
            "maximum_mm": max(lengths),
            "median_width_mm": median(p["minor_mm"] for p in projections),
            "bands": [{"label": label, "count": sum(lo <= length < hi for length in lengths)}
                      for lo, hi, label in bands],
        }
    return {"classification": classification, "count": total, "sizes": sizes}
