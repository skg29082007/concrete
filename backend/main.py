"""REST API and local production entry point."""
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID, uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, model_validator

from . import storage
from .crowded import load_crowded_detector
from .guidance import MIX_DESIGN_SCOPE, mix_design_notes
from .model import load_model
from .reporting import csv_report, pdf_report, xlsx_report
from .shapes import FRACTIONS, classify, distribution, included_particles, sample_summary
from .vision import BACKGROUND_WARNING, MAX_BYTES, analyze, decode, jpeg, overlay, reference_mask, segment

DEMO = storage.ROOT / "assets" / "demo-aggregates.png"
WEB = storage.ROOT / "frontend" / "dist"
PositiveMM = Annotated[float, Field(gt=0, le=1000, allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    points: tuple[tuple[Unit, Unit], tuple[Unit, Unit]]
    length_mm: PositiveMM


class Dimensions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    length_mm: PositiveMM
    width_mm: PositiveMM
    thickness_mm: PositiveMM
    fraction: str
    reviewed_outline: Literal["Rounded", "Angular"] | None = None

    @model_validator(mode="after")
    def validate_dimensions(self):
        if not self.length_mm >= self.width_mm >= self.thickness_mm:
            raise ValueError("Enter the dimensions in order: length ≥ width ≥ thickness.")
        if self.fraction not in FRACTIONS:
            raise ValueError("Choose a listed sieve fraction from the physical sieve test.")
        return self


class Inclusion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    included: StrictBool


@asynccontextmanager
async def lifecycle(app):
    storage.initialize()
    app.state.model, app.state.model_status = load_model()
    app.state.crowded = load_crowded_detector()
    yield


app = FastAPI(title="Aggregate Lab API", lifespan=lifecycle)


def public(record):
    data = {key: value for key, value in record.items() if key != "_contours"}
    data["sample_summary"] = sample_summary(record)
    data["mix_design"] = {
        "scope": MIX_DESIGN_SCOPE,
        "notes": mix_design_notes(record["distribution"]),
    }
    return data


def find(db, analysis_id, columns="*"):
    row = db.execute(f"SELECT {columns} FROM analyses WHERE id = ?", (str(analysis_id),)).fetchone()
    if row is None:
        raise HTTPException(404, "Analysis not found.")
    return row


@app.get("/api/config")
def config(request: Request):
    return {"model": request.app.state.model_status,
            "crowded_detection": request.app.state.crowded is not None,
            "fractions": [{"id": name, "thickness_limit_mm": limits[0], "length_limit_mm": limits[1]}
                          for name, limits in FRACTIONS.items()]}


@app.get("/api/mix-design-guide")
def mix_design_guide():
    return FileResponse(storage.ROOT / "docs" / "IS-10262-guide.md", media_type="text/markdown",
                        filename="IS-10262-guide.md")


@app.get("/api/demo/image")
def demo_image():
    return FileResponse(DEMO, media_type="image/png")


def save_analysis(data, name, reference, model, is_demo=False, *, crowded=None, force_crowded=False):
    method = "background"
    try:
        image = decode(data)
        outlines = None if force_crowded else segment(image, reference)
        if crowded is not None and (force_crowded or BACKGROUND_WARNING in outlines[1] or len(outlines[0]) > 150):
            try:
                detection_image = cv2.inpaint(image, reference_mask(image, reference), 3, cv2.INPAINT_TELEA) if reference else image
                outlines = crowded(detection_image)
                method = "crowded"
            except (RuntimeError, ValueError) as error:
                logging.getLogger(__name__).exception("Crowded-photo detection failed for an image")
                if force_crowded:
                    raise HTTPException(503, "Crowded-photo detection could not process this image.") from error
                outlines[1].append("Crowded-photo detection could not run. Review the background-based outlines.")
        particles, contours, warnings, scale = analyze(image, reference, model, contour_result=outlines)
        original = jpeg(image)
        processed = jpeg(overlay(image, particles, contours, inside=method == "crowded"))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error

    record = {
        "id": str(uuid4()), "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name, "is_demo": is_demo, "width": image.shape[1], "height": image.shape[0],
        "mm_per_px": scale, "reference": reference, "uses_model": model is not None,
        "segmentation_method": method,
        "particles": particles, "included_count": len(particles),
        "distribution": distribution(particles), "warnings": warnings,
        "_contours": [contour.tolist() for contour in contours],
    }
    if is_demo:
        record["warnings"].insert(0, "Synthetic demonstration image. No physical specimen or measurements are linked to this image.")
    with storage.transaction(write=True) as db:
        db.execute("""
            INSERT INTO analyses (id, created_at, name, total, is_demo, payload, original, overlay)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (record["id"], record["created_at"], name, len(particles), int(is_demo),
              json.dumps(record), original, processed))
    return public(record)


@app.post("/api/demo", status_code=201)
def run_demo(request: Request):
    return save_analysis(DEMO.read_bytes(), "Demo aggregate tray", None, request.app.state.model, True)


@app.post("/api/analyses", status_code=201)
def run_analysis(request: Request, file: Annotated[UploadFile, File()],
                 reference: Annotated[str | None, Form(max_length=2000)] = None):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Choose an image that is 16 MB or smaller.")
    try:
        calibration = Reference.model_validate_json(reference).model_dump() if reference else None
    except ValidationError as error:
        raise HTTPException(422, "Calibration requires two points on the image and a known positive length.") from error
    filename = (file.filename or "Upload").replace("\\", "/").rsplit("/", 1)[-1].strip()
    filename = "".join(char for char in filename if char.isprintable())[:150] or "Upload"
    return save_analysis(data, filename, calibration, request.app.state.model,
                         crowded=request.app.state.crowded)


@app.post("/api/analyses/{analysis_id}/crowded", status_code=201)
def reanalyze_crowded(analysis_id: UUID, request: Request):
    with storage.transaction() as db:
        row = find(db, analysis_id, "payload, original")
    detector = request.app.state.crowded
    if detector is None:
        raise HTTPException(503, "Crowded-photo detection is unavailable.")
    previous = json.loads(row["payload"])
    return save_analysis(row["original"], previous["name"], previous["reference"],
                         request.app.state.model, is_demo=previous["is_demo"],
                         crowded=detector, force_crowded=True)


@app.get("/api/analyses")
def history(limit: Annotated[int, Query(ge=1, le=100)] = 20,
            offset: Annotated[int, Query(ge=0)] = 0):
    with storage.transaction() as db:
        rows = db.execute("""
            SELECT id, created_at, name, total, is_demo,
                   COALESCE(json_extract(payload, '$.included_count'), total) AS included_count
            FROM analyses
            ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?
        """, (limit + 1, offset)).fetchall()
    return {"items": [dict(row) for row in rows[:limit]], "has_more": len(rows) > limit}


@app.get("/api/analyses/{analysis_id}")
def get_analysis(analysis_id: UUID):
    with storage.transaction() as db:
        return public(json.loads(find(db, analysis_id, "payload")["payload"]))


@app.get("/api/analyses/{analysis_id}/image/{kind}")
def get_image(analysis_id: UUID, kind: Literal["original", "overlay"]):
    with storage.transaction() as db:
        blob = find(db, analysis_id, kind)[kind]
    return Response(blob, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.put("/api/analyses/{analysis_id}/particles/{particle_id}/dimensions")
def update_dimensions(analysis_id: UUID, particle_id: int, dimensions: Dimensions):
    return set_dimensions(analysis_id, particle_id, dimensions.model_dump())


@app.delete("/api/analyses/{analysis_id}/particles/{particle_id}/dimensions")
def clear_dimensions(analysis_id: UUID, particle_id: int):
    return set_dimensions(analysis_id, particle_id, None)


def set_dimensions(analysis_id, particle_id, dimensions):
    def apply_dimensions(particle, record):
        if record["is_demo"] and dimensions:
            raise HTTPException(422, "Use a physical aggregate specimen to record verified dimensions.")
        particle["dimensions"] = dimensions
        classify(particle)

    return modify_particle(analysis_id, particle_id, apply_dimensions)


@app.put("/api/analyses/{analysis_id}/particles/{particle_id}/inclusion")
def update_inclusion(analysis_id: UUID, particle_id: int, change: Inclusion):
    def apply_inclusion(particle, _record):
        particle["included"] = change.included

    return modify_particle(analysis_id, particle_id, apply_inclusion)


def modify_particle(analysis_id, particle_id, apply_change):
    with storage.transaction(write=True) as db:
        row = find(db, analysis_id, "payload, original")
        record = json.loads(row["payload"])
        if particle_id < 1 or particle_id > len(record["particles"]):
            raise HTTPException(404, "Particle not found.")
        apply_change(record["particles"][particle_id - 1], record)
        included = included_particles(record["particles"])
        record["included_count"] = len(included)
        record["distribution"] = distribution(included)
        contours = [np.asarray(contour, np.int32) for contour in record["_contours"]]
        image = cv2.imdecode(np.frombuffer(row["original"], np.uint8), cv2.IMREAD_COLOR)
        inside = record.get("segmentation_method") == "crowded"
        processed = jpeg(overlay(image, record["particles"], contours, inside=inside))
        db.execute("UPDATE analyses SET payload = ?, overlay = ? WHERE id = ?",
                   (json.dumps(record), processed, str(analysis_id)))
    return public(record)


@app.get("/api/analyses/{analysis_id}/export/{filetype}")
def export(analysis_id: UUID, filetype: Literal["pdf", "csv", "xlsx"], summary: bool = False):
    with storage.transaction() as db:
        row = find(db, analysis_id)
    record = json.loads(row["payload"])
    if filetype == "pdf":
        data = pdf_report(record, row["original"], row["overlay"], summary=summary)
        media_type = "application/pdf"
    elif filetype == "xlsx":
        data = xlsx_report(record, summary_only=summary)
        media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        data, media_type = csv_report(record, summary=summary), "text/csv"
    return Response(data, media_type=media_type, headers={
        "Content-Disposition": f'attachment; filename="aggregate-{analysis_id}.{filetype}"',
        "Cache-Control": "no-store",
    })


if WEB.joinpath("index.html").is_file():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="frontend")
else:
    @app.get("/")
    def build_help():
        return {"message": "Build frontend/dist with npm run build or start Vite for development."}
