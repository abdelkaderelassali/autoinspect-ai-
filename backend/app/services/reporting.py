"""PDF inspection sheet generation (cahier des charges §2 — Reporting)."""
from __future__ import annotations

import io
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app import taxonomy

VERDICT_LABEL = {
    "CONFORME": ("CONFORME", colors.HexColor("#2e7d32")),
    "NON_CONFORME": ("NON CONFORME", colors.HexColor("#c62828")),
    "MANUAL_REVIEW": ("INSPECTION MANUELLE REQUISE", colors.HexColor("#ef6c00")),
}


def _img(path: str | None, max_w: float, max_h: float):
    if not path or not Path(path).is_file():
        return Paragraph("<i>n/d</i>", getSampleStyleSheet()["Normal"])
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w, h = im.size
    s = min(max_w / w, max_h / h)
    return Image(path, width=w * s, height=h * s)


def build_pdf(insp) -> bytes:
    """Render an inspection (ORM object) to a one/two page A4 PDF."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm,
                            title=f"Fiche d'inspection {insp.id}", author="AutoInspect AI")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=17, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
    small = ParagraphStyle("small", parent=ss["Normal"], fontSize=8.5, textColor=colors.HexColor("#555"))
    body = ParagraphStyle("body", parent=ss["Normal"], fontSize=9.5)
    story = []

    story.append(Paragraph("AutoInspect AI — Fiche d'inspection", h1))
    story.append(Paragraph(f"Inspection <b>{insp.id}</b> · {insp.created_at:%d/%m/%Y %H:%M:%S} UTC", small))
    story.append(Spacer(1, 6))

    label, col = VERDICT_LABEL.get(insp.verdict, (insp.verdict, colors.black))
    verdict_tbl = Table([[Paragraph(f"<font color='white' size='15'><b>{label}</b></font>", body)]],
                        colWidths=[180 * mm], rowHeights=[12 * mm])
    verdict_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), col),
                                     ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                     ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    story.append(verdict_tbl)
    story.append(Spacer(1, 4))
    for r in insp.reasons or []:
        story.append(Paragraph(f"• {r}", body))

    story.append(Paragraph("Informations", h2))
    meta = [
        ["Fichier", insp.filename, "Résolution", f"{insp.width}×{insp.height}px"],
        ["Pièce", insp.part_type or "—", "Référence", insp.part_reference or "—"],
        ["Opérateur", insp.operator or "—", "Modèle", Path(insp.model_version or "—").name],
        ["Défauts", str(insp.num_defects), "Surface défaut",
         f"{insp.total_defect_area} px² ({insp.defect_area_ratio * 100:.3f} %)"],
        ["PatchCore", f"{insp.anomaly_status or '—'}"
                      + (f" (score {insp.anomaly_score:.3f})" if insp.anomaly_score is not None else ""),
         "Temps total", f"{(insp.timings_ms or {}).get('total', 0):.0f} ms"],
    ]
    t = Table(meta, colWidths=[25 * mm, 65 * mm, 28 * mm, 62 * mm])
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#555")),
        ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor("#555")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#ccc")),
    ]))
    story.append(t)

    story.append(Paragraph("Visualisations", h2))
    iw, ih = 88 * mm, 66 * mm
    grid = Table([
        [_img(insp.overlay_path or insp.original_path, iw, ih), _img(insp.heatmap_path, iw, ih)],
        [Paragraph("Segmentation des défauts", small),
         Paragraph(f"Carte d'activation XAI ({(insp.xai_method or '').upper()})", small)],
    ], colWidths=[90 * mm, 90 * mm])
    grid.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    story.append(grid)

    story.append(Paragraph("Détail des défauts", h2))
    if insp.defects:
        rows = [["#", "Classe", "Gravité", "Confiance", "Surface (px²)", "Boîte englobante"]]
        for d in sorted(insp.defects, key=lambda d: d.det_index):
            rows.append([str(d.det_index), f"{d.class_name} ({taxonomy.LABELS_FR.get(d.class_name, '')})",
                         d.severity, f"{d.confidence:.2f}", str(d.area_pixels),
                         ", ".join(f"{v:.0f}" for v in d.bbox)])
        dt = Table(rows, colWidths=[8 * mm, 45 * mm, 20 * mm, 20 * mm, 25 * mm, 62 * mm], repeatRows=1)
        dt.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#ccc")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
        ]))
        story.append(dt)
    else:
        story.append(Paragraph("Aucun défaut détecté par le modèle de segmentation.", body))

    if insp.review_status:
        story.append(Paragraph("Revue opérateur", h2))
        story.append(Paragraph(f"Décision finale : <b>{insp.review_status}</b> — {insp.review_comment or ''}", body))

    story.append(Spacer(1, 10))
    story.append(Paragraph("Document généré automatiquement par AutoInspect AI. "
                           "Les décisions « Inspection manuelle » doivent être validées par un opérateur qualifié.",
                           small))
    doc.build(story)
    return buf.getvalue()
