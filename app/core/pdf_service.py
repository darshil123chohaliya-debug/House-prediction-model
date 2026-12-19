import io
from datetime import datetime
from typing import Any, Dict, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config.settings import APP_NAME, APP_TAGLINE, POSTED_BY_LABELS
from core.utils import format_inr, format_inr_compact, format_timestamp


NAVY = colors.HexColor("#0B1F3A")
NAVY_MID = colors.HexColor("#1E3A5F")
TEAL = colors.HexColor("#0D9488")
TEAL_BG = colors.HexColor("#F0FDFA")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F4F7FB")
BORDER = colors.HexColor("#CBD5E1")
WHITE = colors.white


def _pdf_inr(amount: float) -> str:
    """Use 'Rs.' because built-in ReportLab Helvetica font lacks the ₹ glyph."""
    return format_inr(amount).replace("₹", "Rs. ")


def _pdf_compact(amount: float) -> str:
    return format_inr_compact(amount).replace("₹", "Rs. ")


def generate_prediction_pdf(
    prediction: Dict[str, Any],
    user_name: str,
    user_email: str,
    property_label: str = "",
    prediction_id: Optional[int] = None,
) -> bytes:
    """Generate a polished Indian real estate PDF valuation report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"{APP_NAME} - Indian Property Valuation Report",
        author=APP_NAME,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BrandTitle", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=22, textColor=WHITE, spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "BrandSubtitle", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.5, textColor=colors.HexColor("#CCFBF1"),
    )
    section_style = ParagraphStyle(
        "SectionHead", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=12, textColor=NAVY, spaceBefore=12, spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextDark", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.5, leading=14, textColor=SLATE,
    )
    hero_label = ParagraphStyle(
        "HeroLabel", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=8.5, textColor=TEAL, spaceAfter=2,
    )
    hero_value = ParagraphStyle(
        "HeroValue", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=24, textColor=NAVY, spaceAfter=2,
    )
    footer_style = ParagraphStyle(
        "FooterNote", parent=styles["Normal"], fontName="Helvetica-Oblique",
        fontSize=8, leading=11, textColor=colors.HexColor("#64748B"),
    )

    story = []
    report_ref = f"IN-{prediction_id:05d}" if prediction_id else f"IN-{datetime.now().strftime('%Y%m%d%H%M')}"
    generated_at = format_timestamp(prediction.get("created_at", datetime.now().isoformat()))
    model_used = prediction.get("model_name") or "Weighted Indian ML Ensemble"

    header_tbl = Table(
        [
            [
                Paragraph(APP_NAME, title_style),
                Paragraph(
                    f"<font size='8' color='#CCFBF1'>REPORT REF</font><br/>"
                    f"<b><font size='11' color='#FFFFFF'>{report_ref}</font></b>",
                    ParagraphStyle("RefRight", parent=body_style, alignment=2),
                ),
            ],
            [
                Paragraph(f"{APP_TAGLINE} • Valuation Report", subtitle_style),
                Paragraph(
                    f"<font size='8' color='#CBD5E1'>{generated_at}</font>",
                    ParagraphStyle("DateRight", parent=body_style, alignment=2),
                ),
            ],
        ],
        colWidths=[118 * mm, 56 * mm],
    )
    header_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), NAVY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 14),
            ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ("TOPPADDING", (0, 0), (-1, 0), 12),
            ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
            ("LINEBELOW", (0, 1), (-1, 1), 3, TEAL),
        ])
    )
    story.append(header_tbl)
    story.append(Spacer(1, 14))

    meta_data = [
        ["Prepared For", user_name, "Property", property_label or "Indian Residential Property"],
        ["Account Email", user_email, "Model Engine", model_used[:36]],
    ]
    meta_tbl = Table(meta_data, colWidths=[30 * mm, 57 * mm, 30 * mm, 57 * mm])
    meta_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("TEXTCOLOR", (0, 0), (0, -1), NAVY_MID),
            ("TEXTCOLOR", (2, 0), (2, -1), NAVY_MID),
            ("TEXTCOLOR", (1, 0), (1, -1), SLATE),
            ("TEXTCOLOR", (3, 0), (3, -1), SLATE),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.35, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 14))

    pred_inr = float(prediction.get("predicted_price_inr", 0))
    pred_lacs = float(prediction.get("predicted_price_lacs", pred_inr / 1e5))
    ppsqft = float(prediction.get("price_per_sqft", 0))
    lower_inr = prediction.get("lower_inr")
    upper_inr = prediction.get("upper_inr")

    range_line = ""
    if lower_inr is not None and upper_inr is not None and upper_inr > lower_inr:
        range_line = f"Estimated Range: {_pdf_compact(lower_inr)} – {_pdf_compact(upper_inr)}"

    hero_tbl = Table(
        [
            [
                Paragraph("ESTIMATED MARKET VALUE (INR)", hero_label),
                Paragraph("PRICE IN LAKHS / RATE PER SQ. FT.", hero_label),
            ],
            [
                Paragraph(_pdf_inr(pred_inr), hero_value),
                Paragraph(
                    f"<font size='16' color='#1E3A5F'><b>Rs. {pred_lacs:,.2f} Lakhs</b></font><br/>"
                    f"<font size='9' color='#475569'>Approx. {_pdf_inr(ppsqft)} / Sq. Ft.</font>",
                    body_style,
                ),
            ],
            [
                Paragraph(f"<font size='9' color='#0D9488'><b>Compact Format: {_pdf_compact(pred_inr)}</b></font>", body_style),
                Paragraph(f"<font size='8.5' color='#475569'>{range_line}</font>", body_style),
            ],
        ],
        colWidths=[102 * mm, 72 * mm],
    )
    hero_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), TEAL_BG),
            ("BOX", (0, 0), (-1, -1), 1.0, TEAL),
            ("LINEBEFORE", (1, 0), (1, -1), 0.5, colors.HexColor("#99F6E4")),
            ("LEFTPADDING", (0, 0), (-1, -1), 14),
            ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ("TOPPADDING", (0, 0), (-1, 0), 12),
            ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    story.append(hero_tbl)
    story.append(Spacer(1, 10))

    inputs = prediction.get("inputs", prediction)
    posted_code = str(inputs.get("posted_by", "Dealer"))
    possession = "Ready to Move" if int(inputs.get("ready_to_move", 1)) == 1 else "Under Construction"
    rera_txt = "RERA Registered" if int(inputs.get("rera", 0)) == 1 else "Not RERA Registered"
    txn_txt = "Resale Property" if int(inputs.get("resale", 1)) == 1 else "New / Primary Booking"

    story.append(Paragraph("Indian Property Specifications", section_style))
    feat_rows = [
        ["Property Attribute", "Value", "Details"],
        ["State", str(inputs.get("state", "—")), "Indian state / UT"],
        ["City", str(inputs.get("city", "—")), "Primary city / metro market"],
        ["Locality / Area", str(inputs.get("locality", "—")), "Micro-market / neighborhood"],
        ["Configuration", f"{int(inputs.get('bhk_no', 0))} {inputs.get('bhk_or_rk', 'BHK')}", "Residential unit layout"],
        ["Built-up Area", f"{float(inputs.get('square_ft', 0)):,.0f} Sq. Ft.", "Total carpet / built-up area"],
        ["Possession Status", possession, "Current construction readiness"],
        ["RERA Approval", rera_txt, "Regulatory registration status"],
        ["Transaction Type", txn_txt, "Resale vs new developer booking"],
        ["Posted / Listed By", POSTED_BY_LABELS.get(posted_code, posted_code), f"Dataset category: {posted_code}"],
    ]
    feat_tbl = Table(feat_rows, colWidths=[44 * mm, 52 * mm, 78 * mm], repeatRows=1)
    feat_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 9),
            ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
            ("TEXTCOLOR", (0, 1), (0, -1), NAVY_MID),
            ("FONTNAME", (1, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 8.8),
            ("TEXTCOLOR", (1, 1), (-1, -1), SLATE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("LINEBELOW", (0, 0), (-1, -1), 0.3, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(feat_tbl)
    story.append(Spacer(1, 18))

    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=8))
    story.append(
        Paragraph(
            f"<b>Important Disclaimer:</b> This figure is an <b>estimated market value in Indian Rupees (INR)</b> "
            f"generated by {APP_NAME} using machine learning trained directly on Indian residential property listings "
            "(dataset/train.csv). It is <b>not a guaranteed selling price</b>, registered stamp-duty circle rate, "
            "or formal legal valuation. Actual prices vary with floor number, building age, furnishing, parking, "
            "amenities, and negotiation.",
            footer_style,
        )
    )

    doc.build(story)
    return buffer.getvalue()
