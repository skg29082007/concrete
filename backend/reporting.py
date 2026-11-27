"""Generate downloadable evidence from a single saved analysis snapshot."""
import csv
from io import BytesIO, StringIO
from xml.sax.saxutils import escape

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image as PILImage
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .guidance import MIX_DESIGN_SCOPE, mix_design_notes
from .shapes import UNKNOWN, included_particles, sample_summary

INK = colors.HexColor("#142f2b")
MUTED = colors.HexColor("#45615c")
PAPER = colors.HexColor("#edf5f2")
PERCENTAGES = "Distribution by count of included particles. Laboratory indices use mass."
SIZE_SCOPE = "Size bands use the longest visible axis in the photo. Laboratory grading uses sieves."
SCALE_REQUIRED = "Photo scale required for dimensions in millimetres."
GEOMETRY_COLUMNS = {
    "area_px2": "Area (px²)", "perimeter_px": "Perimeter (px)", "diameter_px": "Eq. diameter (px)",
    "major_px": "Major axis (px)", "minor_px": "Minor axis (px)", "circularity": "Circularity",
    "roundness": "Roundness", "solidity": "Solidity", "aspect_ratio": "Aspect ratio",
    "corners": "Corner count", "angularity": "Contour angularity", "rectangularity": "Rectangularity",
}
PROJECTION_COLUMNS = {
    "area_mm2": "Projected area (mm²)", "perimeter_mm": "Projected perimeter (mm)",
    "diameter_mm": "Projected eq. diameter (mm)", "major_mm": "Projected major (mm)",
    "minor_mm": "Projected minor (mm)",
}
PARTICLE_HEADER = [
    "Particle ID", "Classification", "Evidence status", "Visual outline", "Model prediction",
    "Model confidence", "Visual explanation", *GEOMETRY_COLUMNS.values(), *PROJECTION_COLUMNS.values(),
    "Measured length (mm)", "Measured width (mm)", "Measured thickness (mm)",
    "Sieve fraction (passing/retained mm)", "Reviewed outline", "Thickness gauge limit (mm)",
    "Length gauge limit (mm)", "Flaky check", "Elongated check", "Review status",
]


def review_status(particle):
    return "Included" if particle.get("included", True) else "Excluded"


def particle_rows(record):
    for particle in record["particles"]:
        visual = particle["visual"]
        projection = particle["projection"] or {}
        dimensions = particle["dimensions"] or {}
        check = particle["check"] or {}
        yield [
            particle["id"], particle["label"], particle["status"], visual["label"],
            visual["prediction"], visual["confidence"], visual["reason"],
            *(particle["geometry"][key] for key in GEOMETRY_COLUMNS),
            *(projection.get(key) for key in PROJECTION_COLUMNS),
            *(dimensions.get(key) for key in ("length_mm", "width_mm", "thickness_mm", "fraction", "reviewed_outline")),
            *(check.get(key) for key in ("thickness_limit_mm", "length_limit_mm", "flaky", "elongated")),
            review_status(particle),
        ]


def size_rows(record, sample):
    sizes = sample["sizes"]
    if not sizes:
        yield ["Projected sizes", "No clear outlines to measure." if record["mm_per_px"] else SCALE_REQUIRED]
        return
    yield ["Projected sizes", SIZE_SCOPE]
    yield ["Measured outlines", sizes["count"]]
    yield ["Minimum (mm)", sizes["minimum_mm"]]
    yield ["Median (mm)", sizes["median_mm"]]
    yield ["Maximum (mm)", sizes["maximum_mm"]]
    yield ["Median projected width (mm)", sizes["median_width_mm"]]
    yield ["Projected size band", "Count"]
    for band in sizes["bands"]:
        yield [band["label"], band["count"]]


def csv_report(record, *, summary=False):
    output = StringIO(newline="")
    writer = csv.writer(output)
    if summary:
        sample = sample_summary(record)
        writer.writerow(["Analysis ID", record["id"]])
        writer.writerow(["Analyzed at (UTC)", record["created_at"]])
        writer.writerow(["Sample classification", sample["classification"]])
        writer.writerow(["Included outlines", sample["count"]])
        writer.writerow(["Classification", "Count", "Share (%)"])
        writer.writerows([item["label"], item["count"], item["percentage"]] for item in record["distribution"])
        writer.writerows(size_rows(record, sample))
        return output.getvalue().encode("utf-8-sig")
    writer.writerow(["Analysis ID", "Analyzed at (UTC)", "Synthetic sample", *PARTICLE_HEADER])
    for row in particle_rows(record):
        writer.writerow([record["id"], record["created_at"], record["is_demo"], *row])
    return output.getvalue().encode("utf-8-sig")


def xlsx_report(record, *, summary_only=False):
    workbook = Workbook()
    summary = workbook.active
    summary.title = "Summary"
    sample = sample_summary(record)
    included_count = sample["count"]
    info = [
        ["Aggregate Lab", "Shape analysis"],
        ["Analysis ID", record["id"]],
        ["Analyzed at (UTC)", record["created_at"]],
        ["Source", "Synthetic demonstration" if record["is_demo"] else "User image"],
        ["Particles detected", len(record["particles"])],
        ["Included in distribution", included_count],
        ["Excluded during review", len(record["particles"]) - included_count],
        ["Scale (mm/px)", record["mm_per_px"]],
        ["Distribution", PERCENTAGES],
        [],
        ["Classification", "Count", "Share of included particles"],
    ]
    for row in info:
        summary.append(row)
    for item in record["distribution"]:
        summary.append([item["label"], item["count"], item["percentage"] / 100])
        summary.cell(summary.max_row, 3).number_format = "0.0%"
    for warning in record["warnings"]:
        summary.append(["Image note", warning])
        summary.row_dimensions[summary.max_row].height = 33
    summary.column_dimensions["A"].width = 28
    summary.column_dimensions["B"].width = 68
    summary.column_dimensions["C"].width = 26
    summary.freeze_panes = "A12"
    sheets = [(summary, (1, 11))]
    if summary_only:
        summary.append(["Sample classification", sample["classification"]])
        for row in size_rows(record, sample):
            summary.append(row)
    else:
        details = workbook.create_sheet("Particles")
        details.append(PARTICLE_HEADER)
        for row in particle_rows(record):
            details.append(row)
            details.cell(details.max_row, 6).number_format = "0.0%"
        details.freeze_panes = "C2"
        details.auto_filter.ref = details.dimensions
        for i, title in enumerate(PARTICLE_HEADER, 1):
            details.column_dimensions[get_column_letter(i)].width = 54 if i == 7 else max(13, min(34, len(title) + 3))
        sheets.append((details, (1,)))
    for sheet, headers in sheets:
        for cells in sheet.iter_rows():
            for cell in cells:
                header = cell.row in headers
                cell.font = Font(name="Calibri", size=11, bold=header, color="FFFFFF" if header else "19332E")
                cell.alignment = Alignment(vertical="center", wrap_text=sheet == summary or cell.column in (3, 7))
                fill = "184F46" if header else ("EAF4F0" if cell.row % 2 == 0 else "FFFFFF")
                cell.fill = PatternFill("solid", fgColor=fill)
            if sheet.row_dimensions[cells[0].row].height is None:
                sheet.row_dimensions[cells[0].row].height = 27
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def report_charts(record):
    chart = Drawing(500, 140)
    chart.add(String(8, 124, "Share by shape", fontName="Helvetica-Bold", fontSize=10, fillColor=INK))
    chart.add(String(246, 124, "Particle count by shape", fontName="Helvetica-Bold", fontSize=10, fillColor=INK))
    items = record["distribution"]
    nonempty = [item for item in items if item["count"]]
    if nonempty:
        pie = Pie()
        pie.x, pie.y, pie.width, pie.height = 9, 16, 98, 98
        pie.data = [item["count"] for item in nonempty]
        pie.startAngle = 90
        pie.simpleLabels = False
        for index, item in enumerate(nonempty):
            pie.slices[index].fillColor = colors.HexColor(item["color"])
            pie.slices[index].strokeColor = colors.white
        chart.add(pie)
    else:
        chart.add(String(12, 65, "No included particles", fontName="Helvetica", fontSize=9, fillColor=MUTED))
    maximum = max(1, *(item["count"] for item in items))
    for index, item in enumerate(items):
        y = 104 - index * 16
        color = colors.HexColor(item["color"])
        label = "Flaky + Elongated" if item["label"] == "Flaky and Elongated" else item["label"]
        chart.add(Rect(116, y - 1, 7, 7, fillColor=color, strokeColor=None))
        chart.add(String(127, y, label, fontName="Helvetica", fontSize=8, fillColor=INK))
        chart.add(String(235, y, f'{item["percentage"]:g}%', textAnchor="end", fontName="Helvetica", fontSize=8, fillColor=MUTED))
        chart.add(String(246, y, label, fontName="Helvetica", fontSize=8, fillColor=INK))
        chart.add(Rect(326, y - 2, 145, 9, fillColor=PAPER, strokeColor=None))
        if item["count"]:
            chart.add(Rect(326, y - 2, 145 * item["count"] / maximum, 9, fillColor=color, strokeColor=None))
        chart.add(String(490, y, str(item["count"]), textAnchor="end", fontName="Helvetica", fontSize=8, fillColor=MUTED))
    return chart


def pdf_report(record, original, overlay, *, summary=False):
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, leftMargin=42, rightMargin=42,
                            topMargin=40, bottomMargin=43, title="Aggregate Lab | Shape Analysis")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("ReportTitle", fontName="Helvetica-Bold", fontSize=27,
                              leading=32, textColor=INK, spaceAfter=8))
    styles.add(ParagraphStyle("Meta", fontSize=9, leading=13, textColor=MUTED, spaceAfter=4))
    styles.add(ParagraphStyle("ReportHeading", fontName="Helvetica-Bold", fontSize=14,
                              leading=17, textColor=INK, spaceBefore=13, spaceAfter=7))
    styles.add(ParagraphStyle("Cell", fontSize=8, leading=11, textColor=INK, wordWrap="CJK"))
    styles.add(ParagraphStyle("TableHead", fontName="Helvetica-Bold", fontSize=8, leading=11,
                              textColor=colors.white))
    styles.add(ParagraphStyle("ImageLabel", parent=styles["Cell"], alignment=TA_CENTER))
    styles["BodyText"].textColor = INK
    styles["BodyText"].leading = 14

    def para(value, style="BodyText"):
        return Paragraph(escape(str(value)), styles[style])

    def photo(data):
        with PILImage.open(BytesIO(data)) as image:
            width, height = image.size
        scale = min(245 / width, 162 / height)
        return Image(BytesIO(data), width=width * scale, height=height * scale)

    included = included_particles(record["particles"])
    excluded = len(record["particles"]) - len(included)
    boundary_caption = "Numbered particle boundaries (X = excluded)" if excluded else "Numbered particle boundaries"
    photos = photo(original) if summary else Table(
        [[photo(original), photo(overlay)],
         [para("Original image", "ImageLabel"), para(boundary_caption, "ImageLabel")]],
        colWidths=[250, 250], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")])
    unresolved = sum(p["label"] == UNKNOWN for p in included)
    dimensional = sum(p["check"] is not None for p in included)
    conclusion = (
        f"{len(record['particles'])} detections, {len(included)} included and {excluded} excluded after review. "
        f"Of the included particles, {dimensional} have dimension checks and {unresolved} are unclassified."
    )
    if summary:
        sample = sample_summary(record)
        conclusion = f'{sample["classification"]} across {sample["count"]} included outlines.'
    elif record["is_demo"]:
        conclusion += " The synthetic sample demonstrates the workflow."
    story = [
        para("AGGREGATE LAB  /  CONCRETE TECHNOLOGY", "Meta"),
        para("Aggregate shape analysis", "ReportTitle"),
        para(f'Analyzed at {record["created_at"].replace("T", " ").replace("+00:00", " UTC")}', "Meta"),
        para(f'Source image: {record["name"]}', "Meta"),
        *([para("Synthetic demonstration", "Meta")] if record["is_demo"] else []),
        Spacer(1, 9), photos, para("Shape distribution", "ReportHeading"), report_charts(record),
        para(PERCENTAGES, "Meta"), para("Conclusion", "ReportHeading"), para(conclusion),
    ]
    if summary:
        story.append(para("Projected sizes", "ReportHeading"))
        for label, result in size_rows(record, sample):
            display = f"{result:.1f}" if isinstance(result, float) else result
            story.append(para(f"{label} · {display}", "Meta"))
        if record.get("segmentation_method") == "crowded":
            story.append(para("Touching, hidden or cut-off stones can affect the result.", "Meta"))
    elif record["warnings"]:
        story.append(para("Image notes", "ReportHeading"))
        story.extend(para(warning, "Meta") for warning in record["warnings"])
    if record["mm_per_px"]:
        story.append(para(f'Image plane scale: {record["mm_per_px"]:.5g} mm/px. Projected measurements depend on camera alignment.', "Meta"))
    if record["particles"] and not summary:
        story.extend([PageBreak(), para("Particle measurements", "ReportTitle"),
                      para("Px values describe the visible outline. Calibrated projections and operator measurements are shown when available. Confidence is a model probability for the stated prediction.", "Meta")])
        heads = ["ID", "Classification & evidence", "Outline geometry", "Dimension evidence"]
        rows = [[para(head, "TableHead") for head in heads]]
        for p in record["particles"]:
            v, g = p["visual"], p["geometry"]
            prediction = f'{v["prediction"]} ({v["confidence"]:.1%})' if v["prediction"] else "Unavailable"
            status = f'{review_status(p)}. {p["label"]} | {p["status"]}. Model: {prediction}. {v["reason"]}'
            geometry = (
                f'Area {g["area_px2"]:g} px². Perimeter {g["perimeter_px"]:g} px. '
                f'Eq. diameter {g["diameter_px"]:g} px. Axes {g["major_px"]:g} × {g["minor_px"]:g} px. '
                f'Circularity {g["circularity"]:g}. Roundness {g["roundness"]:g}. Solidity {g["solidity"]:g}. '
                f'Aspect ratio {g["aspect_ratio"]:g}. Corners {g["corners"]}. Angularity {g["angularity"]:g}. '
                f'Rectangularity {g["rectangularity"]:g}.'
            )
            evidence = []
            if p["projection"]:
                projected = p["projection"]
                evidence.append(f'Projected area {projected["area_mm2"]:g} mm², perimeter {projected["perimeter_mm"]:g} mm, '
                                f'eq. diameter {projected["diameter_mm"]:g} mm, axes {projected["major_mm"]:g} × {projected["minor_mm"]:g} mm.')
            if p["dimensions"]:
                d, check = p["dimensions"], p["check"]
                length_limit = f'{check["length_limit_mm"]:g} mm' if check["length_limit_mm"] else "unavailable"
                evidence.append(f'Measured L × W × T {d["length_mm"]:g} × {d["width_mm"]:g} × {d["thickness_mm"]:g} mm. '
                                f'Sieve {d["fraction"]} mm. Gauge limits: thickness {check["thickness_limit_mm"]:g} mm, length {length_limit}.')
                flagged = {True: "yes", False: "no", None: "unavailable"}
                evidence.append(f'Flaky {flagged[check["flaky"]]}. Elongated {flagged[check["elongated"]]}.')
                if d["reviewed_outline"]:
                    evidence.append(f'Reviewed outline: {d["reviewed_outline"]}.')
            rows.append([para(s, "Cell") for s in (p["id"], status, geometry, " ".join(evidence) or "Unavailable")])
        table = LongTable(rows, colWidths=[24, 140, 182, 154], repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), INK), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PAPER, colors.white]),
            ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(table)

    story.extend([
        para("IS 10262 mix-design notes", "ReportHeading"),
        para(MIX_DESIGN_SCOPE, "Meta"),
    ])
    for item in mix_design_notes(record["distribution"]):
        story.append(para(f'{item["label"]}. {item["note"]}', "Meta"))

    def footer(canvas, document):
        y = 29
        canvas.setStrokeColor(PAPER)
        canvas.line(42, y + 9, A4[0] - 42, y + 9)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(42, y, "Aggregate Lab  /  Particle shape analysis")
        canvas.drawRightString(A4[0] - 42, y, str(document.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()
