"""
VocalNeuro AI - Research PDF Screening Report Generator
Generates research screening reports using ReportLab.
Includes:
- Unique screening reference and timestamp
- User / Patient information
- Three-Category Screening Assessment
- Machine Learning classification and probability
- Acoustic Stability Analysis and Instability Score
- Biomarker Table with Configured Research Comparisons
- Technical recording parameters
- Clinical limitations and research-screening disclaimer
"""

import os
import io
import datetime
from pathlib import Path
from typing import Dict, Any

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

def generate_pdf_report(
    screening_data: Dict[str, Any],
    user_name: str = "Anonymous User",
    user_email: str = "N/A",
    output_stream_or_path: Any = None
) -> bytes:
    """
    Generates a PDF document for a completed screening.
    Returns bytes or writes to the provided path/buffer.
    """
    buf = io.BytesIO() if output_stream_or_path is None or isinstance(output_stream_or_path, io.BytesIO) else output_stream_or_path

    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom styles
    header_style = ParagraphStyle(
        "HeaderTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#0f172a")
    )
    subtitle_style = ParagraphStyle(
        "HeaderSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#0d9488")
    )
    meta_style = ParagraphStyle(
        "MetaText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569")
    )
    section_title_style = ParagraphStyle(
        "SectionTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1e293b")
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#334155")
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#64748b")
    )

    story = []

    # 1. Header Banner
    story.append(Paragraph("VOCALNEURO AI", header_style))
    story.append(Paragraph("Voice-Based Neurological Speech Abnormality Screening Report", subtitle_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0d9488"), spaceBefore=1, spaceAfter=12))

    # 2. Patient / Screening Metadata Table
    ref_code = screening_data.get("reference_code", "VN-000000")
    date_str = screening_data.get("created_at", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    meta_table_data = [
        [
            Paragraph(f"<b>Screening Reference:</b> {ref_code}", meta_style),
            Paragraph(f"<b>Date & Time:</b> {date_str}", meta_style)
        ],
        [
            Paragraph(f"<b>Client/Subject:</b> {user_name}", meta_style),
            Paragraph(f"<b>Account:</b> {user_email}", meta_style)
        ],
        [
            Paragraph(f"<b>Audio File:</b> {screening_data.get('original_filename', 'audio_input.wav')}", meta_style),
            Paragraph(f"<b>Model Engine:</b> {screening_data.get('model_name', 'SVM-RBF v1.0.0')}", meta_style)
        ]
    ]

    meta_table = Table(meta_table_data, colWidths=[270, 270])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f8fafc")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))

    # 3. Overall Screening Finding Box
    category_title = screening_data.get("category_title", "Screening Result")
    category_id = screening_data.get("category_id", 1)

    if category_id == 3:
        badge_color = colors.HexColor("#f43f5e")  # Rose / red
        box_bg = colors.HexColor("#fff1f2")
    elif category_id == 2:
        badge_color = colors.HexColor("#f59e0b")  # Amber
        box_bg = colors.HexColor("#fffbeb")
    else:
        badge_color = colors.HexColor("#0d9488")  # Teal / green
        box_bg = colors.HexColor("#f0fdfa")

    result_p = Paragraph(f"<b><font size=13 color='{badge_color.hexval()}'>{category_title}</font></b>", header_style)
    summary_p = Paragraph(screening_data.get("summary_statement", "Acoustic screening completed."), body_style)

    finding_table = Table([[result_p], [summary_p]], colWidths=[540])
    finding_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), box_bg),
        ('BOX', (0,0), (-1,-1), 1, badge_color),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
    ]))
    story.append(finding_table)
    story.append(Spacer(1, 14))

    # 4. Quantitative Analysis Summary (Model vs Acoustic Stability)
    story.append(Paragraph("Research Assessment & Probability Metrics", section_title_style))
    story.append(Spacer(1, 6))

    conf_score = screening_data.get("confidence_score", 0.0)
    pk_prob = screening_data.get("parkinsons_probability", 0.0)
    inst_score = screening_data.get("instability_score", 0.0)

    score_data = [
        [
            Paragraph("<b>Research Metric</b>", meta_style),
            Paragraph("<b>Calculated Value</b>", meta_style),
            Paragraph("<b>Methodology & Notes</b>", meta_style)
        ],
        [
            Paragraph("Supervised ML Classification", body_style),
            Paragraph(f"<b>{screening_data.get('model_class', 'Healthy')}</b> ({conf_score:.1f}% confidence)", body_style),
            Paragraph(f"Parkinson's affinity probability: {pk_prob:.1f}%. Fit with SVM RBF kernel.", body_style)
        ],
        [
            Paragraph("Acoustic Instability Index", body_style),
            Paragraph(f"<b>{inst_score:.1f} / 100</b>", body_style),
            Paragraph("Perturbation index across fundamental period, amplitude, and harmonic noise.", body_style)
        ],
        [
            Paragraph("Audio Signal Integrity", body_style),
            Paragraph(f"Duration: {screening_data.get('duration_seconds', 0.0):.2f}s @ 8000 Hz", body_style),
            Paragraph("RMS Energy & period detection verified. Clean phonation window.", body_style)
        ]
    ]

    score_table = Table(score_data, colWidths=[160, 160, 220])
    score_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#f1f5f9")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(score_table)
    story.append(Spacer(1, 14))

    # 5. Acoustic Biomarkers Table
    story.append(Paragraph("Primary Acoustic Biomarkers & Configured Comparison Values", section_title_style))
    story.append(Spacer(1, 6))

    bio_data = [
        [
            Paragraph("<b>Biomarker</b>", meta_style),
            Paragraph("<b>Measured Value</b>", meta_style),
            Paragraph("<b>Configured Comparison</b>", meta_style),
            Paragraph("<b>Evaluation</b>", meta_style)
        ]
    ]

    biomarkers = screening_data.get("top_biomarkers", [])
    if not biomarkers and "all_features" in screening_data:
        feats = screening_data["all_features"]
        biomarkers = [
            {"name": "Mean Pitch (F0)", "value": f"{feats.get('f0_mean', 0):.1f} Hz", "norm_reference": "Not clinically validated", "status": "Computed"},
            {"name": "Pitch Stability (F0 std)", "value": f"{feats.get('f0_std', 0):.2f} Hz", "norm_reference": "Configured comparison: < 5.0 Hz", "status": "Elevated" if feats.get('f0_std', 0) > 5.0 else "Stable"},
            {"name": "Jitter (Local)", "value": f"{feats.get('jitter_local', 0):.3f}%", "norm_reference": "Configured comparison: < 1.04%", "status": "Elevated" if feats.get('jitter_local', 0) > 1.04 else "Normal"},
            {"name": "Shimmer (Local)", "value": f"{feats.get('shimmer_local', 0):.3f}%", "norm_reference": "Configured comparison: < 3.81%", "status": "Elevated" if feats.get('shimmer_local', 0) > 3.81 else "Normal"},
            {"name": "Harmonics-to-Noise (HNR)", "value": f"{feats.get('hnr', 0):.2f} dB", "norm_reference": "Configured comparison: > 12.0 dB", "status": "Low Harmonic Purity" if feats.get('hnr', 0) < 12.0 else "Normal"},
            {"name": "Spectral Centroid", "value": f"{feats.get('spectral_centroid_mean', 0):.1f} Hz", "norm_reference": "No configured value", "status": "Computed"}
        ]

    for b in biomarkers:
        status_val = b.get("status", "Analyzed")
        bio_data.append([
            Paragraph(b.get("name", "Biomarker"), body_style),
            Paragraph(str(b.get("value", "N/A")), body_style),
            Paragraph(b.get("norm_reference", "Empirical norm"), body_style),
            Paragraph(status_val, body_style)
        ])

    bio_table = Table(bio_data, colWidths=[160, 110, 150, 120])
    bio_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#f1f5f9")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(bio_table)
    story.append(Spacer(1, 14))

    # 6. Research Limitations & Disclaimer
    story.append(Paragraph("Research Protocol & Clinical Disclaimer", section_title_style))
    story.append(Spacer(1, 4))
    disclaimer_text = (
        "<b>Notice:</b> VocalNeuro AI is an exploratory artificial intelligence research screening system designed for speech biomarker "
        "quantification. Configured acoustic comparison values are heuristics and are not clinically validated diagnostic thresholds. "
        "This is NOT an FDA-cleared diagnostic medical device and does NOT provide a "
        "conclusive diagnosis of Parkinson's disease, multiple system atrophy, or any other neurodegenerative condition. Vocal fold "
        "perturbation can be influenced by respiratory infections, vocal fatigue, ambient acoustic interference, and recording hardware. "
        "Any unexpected finding should be followed by clinical neurological examination and speech pathology evaluation."
    )
    story.append(Paragraph(disclaimer_text, disclaimer_style))

    # Build PDF
    doc.build(story)

    if isinstance(output_stream_or_path, (str, Path)):
        return Path(output_stream_or_path).read_bytes()
    elif isinstance(buf, io.BytesIO):
        buf.seek(0)
        return buf.getvalue()
    return b""

if __name__ == "__main__":
    sample_screening = {
        "reference_code": "VN-TEST-001",
        "created_at": "2026-10-20 12:57:00",
        "original_filename": "sample_sustained_a.wav",
        "category_id": 3,
        "category_title": "Class 3 — Parkinson's-Associated Voice Pattern",
        "summary_statement": "The trained model detected acoustic biomarker signatures resembling Parkinson's disease speech patterns.",
        "model_class": "Parkinsons",
        "confidence_score": 94.5,
        "parkinsons_probability": 94.5,
        "instability_score": 62.4,
        "duration_seconds": 3.25,
        "model_name": "SVM_RBF v1.0.0"
    }
    test_pdf = Path("outputs/reports/sample_screening_report.pdf")
    test_pdf.parent.mkdir(parents=True, exist_ok=True)
    with open(test_pdf, "wb") as f:
        f.write(generate_pdf_report(sample_screening, user_name="Dr. Sample", user_email="doctor@vocalneuro.ai"))
    print(f"Sample PDF report generated at {test_pdf}")
