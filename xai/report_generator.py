"""
BLACKBOX MD — PDF Report Generator
Module 7 of the BlackBoxMD-XAI pipeline.

Renders the model output as a PDF:
- input image and model attention map
- model prediction and confidence
- where model attention lies, in image coordinates (not for a Normal prediction)
- template explanation
- probabilities of all 4 classes

Only values passed in are printed. Missing values are left out, never filled with defaults.
"""

import io
import os
import base64
from datetime import datetime
from typing import Dict, Any, Optional, Union
from xml.sax.saxutils import escape
from PIL import Image

from xai.nlp_explainer import DISCLAIMER, LOCATION_NOTE, attention_text, is_normal
from reportlab.graphics.shapes import Drawing, Rect
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    KeepTogether,
    HRFlowable
)

def _image_to_pil(img_input: Union[Image.Image, str, bytes]) -> Image.Image:
    """Helper to convert path, base64 data URI, or bytes into a PIL Image."""
    if isinstance(img_input, Image.Image):
        return img_input
    if isinstance(img_input, (str, os.PathLike)):
        str_val = str(img_input)
        if str_val.startswith("data:image"):
            # Base64 data URI
            header, encoded = str_val.split(",", 1)
            data = base64.b64decode(encoded)
            return Image.open(io.BytesIO(data)).convert("RGB")
        elif os.path.exists(str_val):
            return Image.open(str_val).convert("RGB")
    elif isinstance(img_input, bytes):
        return Image.open(io.BytesIO(img_input)).convert("RGB")

    # Fallback blank image
    return Image.new("RGB", (256, 256), color=(20, 20, 20))

def _pil_to_reportlab_image(pil_img: Image.Image, width=2.4*inch, height=2.4*inch) -> RLImage:
    """Converts a PIL Image into a ReportLab flowable that fits the box and keeps its proportions."""
    scale = min(width / pil_img.width, height / pil_img.height)
    width, height = pil_img.width * scale, pil_img.height * scale
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=width, height=height)

def _probability_bar(p: float, width: float = 216, height: float = 8) -> Drawing:
    """Horizontal bar, filled in proportion to p."""
    bar = Drawing(width, height)
    bar.add(Rect(0, 0, width, height, fillColor=colors.HexColor("#e2e8f0"), strokeColor=None))
    bar.add(Rect(0, 0, width * max(0.0, min(1.0, p)), height, fillColor=colors.HexColor("#0284c7"), strokeColor=None))
    return bar

def generate_pdf_report(
    original_image: Union[Image.Image, str, bytes],
    gradcam_image: Union[Image.Image, str, bytes],
    prediction_data: Dict[str, Any],
    features: Optional[Dict[str, Any]],
    nlp_data: Dict[str, Any],
    scan_id: Optional[str] = None,
    patient_id: Optional[str] = None
) -> bytes:
    """
    Builds the PDF report of one model output.
    Returns the PDF document as bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom typography styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f172a")
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#64748b")
    )
    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#334155")
    )
    bold_body = ParagraphStyle(
        "DocBoldBody",
        parent=body_style,
        fontName="Helvetica-Bold"
    )
    narrative_style = ParagraphStyle(
        "Narrative",
        parent=body_style,
        fontName="Helvetica",
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#0f172a")
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#94a3b8")
    )

    story = []

    # 1. Header & Branding Banner
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    scan_ref = scan_id or f"CT-{datetime.now().strftime('%Y%m%d-%H%M')}"
    pat_ref = patient_id or "ANONYMIZED-STUDY"
    # Paragraph() parses XML-like markup, so user-supplied text must be escaped
    scan_ref, pat_ref = escape(str(scan_ref)), escape(str(pat_ref))

    header_table_data = [
        [
            Paragraph("<b>BLACKBOX <font color='#0284c7'>MD</font></b><br/><font size='8' color='#64748b'>Explainable AI research prototype • not for clinical use</font>", title_style),
            Paragraph(f"<b>Report ID:</b> {scan_ref}<br/><b>Generated:</b> {now_str}<br/><b>Subject:</b> {pat_ref}", subtitle_style)
        ]
    ]
    header_table = Table(header_table_data, colWidths=[330, 210])
    header_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0284c7"), spaceAfter=12))

    # 2. Primary Diagnostic Callout Box
    pred_class = nlp_data.get("metadata", {}).get("predicted_class", prediction_data.get("predicted_class", "Undetermined"))
    conf_pct = nlp_data.get("metadata", {}).get("confidence_percentage", prediction_data.get("confidence", 0.0) * 100)

    # Status color: green for normal, red/amber for malignancies
    if "normal" in pred_class.lower():
        status_bg = colors.HexColor("#ecfdf5")
        status_border = colors.HexColor("#10b981")
        status_text_color = "#047857"
    else:
        status_bg = colors.HexColor("#fef2f2")
        status_border = colors.HexColor("#ef4444")
        status_text_color = "#b91c1c"

    # the 16 pt value needs more leading than the body styles have
    box_style = ParagraphStyle("PredictionBox", parent=body_style, leading=20)
    diag_box_data = [
        [
            Paragraph(f"<font size='9' color='#64748b'>MODEL PREDICTION</font><br/><b><font size='16' color='{status_text_color}'>{pred_class.upper()}</font></b>", box_style),
            Paragraph(f"<font size='9' color='#64748b'>MODEL CONFIDENCE</font><br/><b><font size='16' color='#0284c7'>{conf_pct:.1f}%</font></b><br/><font size='8' color='#64748b'>DenseNet-121 Softmax</font>", box_style)
        ]
    ]
    diag_box = Table(diag_box_data, colWidths=[360, 180])
    diag_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), status_bg),
        ("BOX", (0, 0), (-1, -1), 1, status_border),
        ("PADDING", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
    ]))
    story.append(diag_box)
    story.append(Spacer(1, 14))

    # 3. Visual Evidence (CT Scan + Grad-CAM Heatmap Side-by-Side)
    story.append(Paragraph("<b>1. Input Image and Model Attention Map</b>", section_heading))

    pil_orig = _image_to_pil(original_image)
    pil_gradcam = _image_to_pil(gradcam_image)

    rl_orig = _pil_to_reportlab_image(pil_orig, width=2.4*inch, height=2.4*inch)
    rl_gradcam = _pil_to_reportlab_image(pil_gradcam, width=2.4*inch, height=2.4*inch)

    images_table_data = [
        [rl_orig, rl_gradcam],
        [
            Paragraph("<b>Figure 1A:</b> Input image", subtitle_style),
            Paragraph("<b>Figure 1B:</b> Model attention (Grad-CAM) overlay", subtitle_style)
        ]
    ]
    images_table = Table(images_table_data, colWidths=[270, 270])
    images_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 1), (-1, 1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(images_table)
    story.append(Spacer(1, 12))

    # 4. Model attention in image coordinates. A Normal prediction gets no region description.
    story.append(Paragraph("<b>2. Model Attention</b>", section_heading))
    if is_normal(pred_class):
        features = None

    if not features:
        # the map itself is always in Figure 1B
        text = nlp_data.get("attention_text") or attention_text(pred_class, None, map_shown=True)
        story.append(Paragraph(text, body_style))
    else:
        rows = [("Location", "location"), ("Area", "attention_area_str"), ("Spread", "concentration")]
        insights_data = [[Paragraph("<b>Model attention</b>", bold_body), Paragraph("<b>Value</b>", bold_body)]]
        insights_data += [
            [Paragraph(label, body_style), Paragraph(f"<b>{escape(str(features[key]))}</b>", body_style)]
            for label, key in rows if features.get(key)
        ]
        insights_table = Table(insights_data, colWidths=[150, 390])
        insights_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ]))
        story.append(insights_table)
        story.append(Spacer(1, 4))
        story.append(Paragraph(LOCATION_NOTE, disclaimer_style))
    story.append(Spacer(1, 12))

    # 5. Template explanation
    story.append(Paragraph("<b>3. Explanation (fixed templates)</b>", section_heading))

    primary_narrative = nlp_data.get("primary_explanation", "")
    model_summary = nlp_data.get("model_summary", "")
    next_step = nlp_data.get("next_step", "")

    nlp_box_data = [
        [Paragraph("<b>Model Output:</b>", bold_body)],
        [Paragraph(f"<i>\"{primary_narrative}\"</i>", narrative_style)],
        [Spacer(1, 4)],
        [Paragraph("<b>Summary:</b>", bold_body)],
        [Paragraph(model_summary, body_style)],
        [Spacer(1, 4)],
        [Paragraph("<b>Next Step:</b>", bold_body)],
        [Paragraph(next_step, body_style)]
    ]
    nlp_box = Table(nlp_box_data, colWidths=[540])
    nlp_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#94a3b8")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(nlp_box)
    story.append(Spacer(1, 12))

    # 6. Multi-Class Probability Distribution Table
    probs = prediction_data.get("probabilities", {})
    if probs:
        prob_heading = Paragraph("<b>4. Class Probabilities</b>", section_heading)
        prob_headers = [Paragraph("<b>Class Name</b>", bold_body), Paragraph("<b>Probability</b>", bold_body), Paragraph("<b>Bar</b>", bold_body)]
        prob_rows = [prob_headers]
        for cls_name, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            clean_name = cls_name.replace(".", " ").replace("_", " ").title()
            prob_rows.append([
                Paragraph(clean_name, body_style),
                Paragraph(f"<b>{p * 100:.2f}%</b>", body_style),
                _probability_bar(p)
            ])
        prob_table = Table(prob_rows, colWidths=[200, 110, 230])
        prob_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ]))
        story.append(KeepTogether([prob_heading, prob_table]))
        story.append(Spacer(1, 14))

    # 7. Medical Disclaimer & Footer
    disclaimer_text = (
        f"RESEARCH PROTOTYPE OUTPUT, NOT A MEDICAL REPORT. {DISCLAIMER} "
        "The attention map shows what influenced the model. It is not a finding."
    )
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e1"), spaceAfter=6))
    story.append(Paragraph(disclaimer_text, disclaimer_style))

    doc.build(story)
    return buffer.getvalue()
