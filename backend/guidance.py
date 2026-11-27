"""Turn included particle labels into preliminary IS 10262 trial-mix notes."""

MIX_DESIGN_SCOPE = (
    "Use these observations for preliminary screening. Confirm aggregate type and grading, "
    "check IS 383 requirements, and verify mix proportions with trial batches."
)

SHAPE_NOTES = {
    "Rounded": (
        "If the supply is confirmed as rounded gravel, consider it when comparing aggregates for "
        "workability or pumped placement. IS 10262 Clause 5.3 allows a lower initial water estimate "
        "for confirmed rounded gravel. Check workability with the actual materials."
    ),
    "Angular": (
        "Test suitable crushed aggregate in conventional concrete trial mixes once the supply meets IS 383. "
        "IS 10262 Table 4 uses angular coarse aggregate as the water-demand reference at 50 mm slump."
    ),
    "Flaky": (
        "Prioritize the stockpile for a representative shape test. Use the combined flakiness and elongation "
        "index and the project specification to decide whether the source can proceed to trial mixes."
    ),
    "Elongated": (
        "Check the representative combined shape index and verify passing and placement in a trial, "
        "especially for pumping or congested reinforcement."
    ),
    "Flaky and Elongated": (
        "Check the representative combined shape index before selecting this supply for trial mixes. "
        "If it fails the applicable limit, select an accepted supply or verify a processed blend."
    ),
    "Unclassified": (
        "Retake a clear, separated overhead image or record the specimen's measured dimensions and sieve fraction. "
        "Confirm the coarse aggregate type before using a shape-specific water adjustment."
    ),
}


def mix_design_notes(distribution):
    return [{"label": item["label"], "note": SHAPE_NOTES[item["label"]]}
            for item in distribution if item["count"] and item["label"] in SHAPE_NOTES]
