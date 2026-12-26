"""Build IDENTICAL PDF and DOCX technical reports from report_content.build_report_blocks()."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image as PILImage

from report_content import (
    COURSE_LABEL,
    PLATFORM_URL,
    PROJECT_ROOT,
    REPORT_TITLE,
    SECTIONS,
    SUBMISSION_DATE,
    TEAM_MEMBERS,
    Block,
    build_report_blocks,
)

PDF_OUT = PROJECT_ROOT / "EE5130_MNIST_Technical_Report.pdf"
DOCX_OUT = PROJECT_ROOT / "EE5130_MNIST_Technical_Report.docx"

# Palette
NAVY = "#1A3E6B"
NAVY_LIGHT = "#EAF0F7"
SLATE = "#334155"
MUTED = "#5C6B7D"
BORDER = "#CBD5E1"
ROW_ALT = "#F6F8FB"
CALLOUT_BG = "#FFF8EC"
CALLOUT_BORDER = "#D97706"
LINK_BLUE = "#1D4ED8"


# ===========================================================================
# PDF BUILDER (ReportLab multiBuild with exact clickable TOC + bookmarks)
# ===========================================================================
def build_pdf(blocks: List[Block], out_path: Path) -> Dict[str, int]:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm, inch
    from reportlab.pdfgen import canvas as pdf_canvas
    from reportlab.platypus import (
        BaseDocTemplate,
        Flowable,
        Frame,
        HRFlowable,
        Image,
        KeepTogether,
        NextPageTemplate,
        PageBreak,
        PageTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
    )

    page_w, page_h = A4
    margin_lr = 1.6 * cm
    margin_top = 1.75 * cm
    margin_bot = 1.6 * cm
    content_w = page_w - 2 * margin_lr

    # Track total pages & bookmark pages across passes
    page_map: Dict[str, int] = {}
    section_entries: List[Tuple[str, str, int]] = []  # (anchor, label, level)

    class _BookmarkAnchor(Flowable):
        def __init__(self, anchor: str, title: str, level: int = 0):
            super().__init__()
            self.anchor = anchor
            self.title = title
            self.level = level
            self.width = 0
            self.height = 0

        def draw(self):
            self.canv.bookmarkPage(self.anchor)
            self.canv.addOutlineEntry(self.title, self.anchor, level=self.level, closed=False)

    class NumberedCanvas(pdf_canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_page_states = []

        def showPage(self):
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                pnum = self._pageNumber
                if pnum > 1:
                    self.saveState()
                    # Header
                    self.setStrokeColor(colors.HexColor(BORDER))
                    self.setLineWidth(0.5)
                    self.line(margin_lr, page_h - 1.25 * cm, page_w - margin_lr, page_h - 1.25 * cm)
                    self.setFont("Helvetica", 7.5)
                    self.setFillColor(colors.HexColor(MUTED))
                    self.drawString(margin_lr, page_h - 1.1 * cm, "EE5130 MNIST Mini Project — Technical Report")
                    self.drawRightString(page_w - margin_lr, page_h - 1.1 * cm, "Supervised Classification & Unsupervised Clustering")
                    # Footer
                    self.line(margin_lr, 1.2 * cm, page_w - margin_lr, 1.2 * cm)
                    self.drawString(margin_lr, 0.8 * cm, f"Platform: {PLATFORM_URL}")
                    self.drawRightString(page_w - margin_lr, 0.8 * cm, f"Page {pnum} of {total_pages}")
                    self.restoreState()
                super().showPage()
            super().save()

    class ReportDoc(BaseDocTemplate):
        def afterFlowable(self, flowable):
            if isinstance(flowable, _BookmarkAnchor):
                page_map[flowable.anchor] = self.page
                self.notify("TOCEntry", (flowable.level, flowable.title, self.page, flowable.anchor))

    # Styles
    base = getSampleStyleSheet()
    s_cover_course = ParagraphStyle("cover_course", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=colors.HexColor(NAVY), alignment=TA_CENTER, spaceAfter=8)
    s_cover_title = ParagraphStyle("cover_title", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=19.5, leading=25, textColor=colors.HexColor("#0F172A"), alignment=TA_CENTER, spaceAfter=12)
    s_cover_sub = ParagraphStyle("cover_sub", parent=base["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=colors.HexColor(MUTED), alignment=TA_CENTER, spaceAfter=16)
    s_h1 = ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, leading=17, textColor=colors.HexColor(NAVY), spaceBefore=12, spaceAfter=5, keepWithNext=True)
    s_h2 = ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=13.5, textColor=colors.HexColor(SLATE), spaceBefore=8, spaceAfter=3.5, keepWithNext=True)
    s_body = ParagraphStyle("body", parent=base["Normal"], fontName="Helvetica", fontSize=8.7, leading=12.4, textColor=colors.HexColor("#1E293B"), alignment=TA_JUSTIFY, spaceAfter=5)
    s_bullet = ParagraphStyle("bullet", parent=s_body, leftIndent=12, bulletIndent=3, spaceAfter=3.2, alignment=TA_LEFT)
    s_callout = ParagraphStyle("callout", parent=s_body, fontSize=8.1, leading=11.4, textColor=colors.HexColor("#78350F"), alignment=TA_LEFT, spaceAfter=0)
    s_caption = ParagraphStyle("caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.4, leading=9.8, textColor=colors.HexColor(MUTED), spaceBefore=2.5, spaceAfter=7, alignment=TA_LEFT)
    s_tcap = ParagraphStyle("tcap", parent=s_caption, spaceBefore=5, spaceAfter=2.5, keepWithNext=True)
    s_link = ParagraphStyle("link", parent=base["Normal"], fontName="Helvetica", fontSize=8.5, leading=12, textColor=colors.HexColor(LINK_BLUE), alignment=TA_LEFT)
    s_toc = ParagraphStyle("toc_item", parent=base["Normal"], fontName="Helvetica", fontSize=8.7, leading=13.5, textColor=colors.HexColor("#1E293B"))
    s_toc_sub = ParagraphStyle("toc_sub", parent=s_toc, fontSize=7.8, leading=11.2, leftIndent=12, textColor=colors.HexColor(MUTED))

    # Build a pass-aware story factory so multiBuild inserts exact TOC page numbers!
    def _build_story(known_pages: Dict[str, int]) -> list:
        story = []

        # ----- FRONT PAGE -----
        story.append(Spacer(1, 0.5 * cm))
        story.append(Paragraph(COURSE_LABEL.upper(), s_cover_course))
        story.append(HRFlowable(width="100%", thickness=2.0, color=colors.HexColor(NAVY), spaceAfter=14))
        story.append(Spacer(1, 0.35 * cm))
        story.append(Paragraph(REPORT_TITLE, s_cover_title))
        story.append(Paragraph(
            "Reproducible Experimental Study · Official MNIST Partition (50,000 Train / 10,000 Val / 10,000 Test) · Fixed Seed 42",
            s_cover_sub,
        ))
        story.append(Spacer(1, 0.2 * cm))

        # Platform link box
        plat_tbl = Table(
            [[Paragraph(
                f'<b>Interactive Mini Exhibition Platform:</b> &nbsp; '
                f'<a href="{PLATFORM_URL}" color="{LINK_BLUE}"><u>{PLATFORM_URL}</u></a>',
                ParagraphStyle("plat", parent=s_cover_sub, fontSize=9.5, leading=13, spaceAfter=0, textColor=colors.HexColor("#0F172A")),
            )]],
            colWidths=[content_w * 0.88],
        )
        plat_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(NAVY_LIGHT)),
            ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor(NAVY)),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        story.append(plat_tbl)
        story.append(Spacer(1, 0.55 * cm))

        # Team table
        story.append(Paragraph("PROJECT TEAM", ParagraphStyle("th", parent=s_cover_course, fontSize=9, spaceAfter=6)))
        team_data = [[
            Paragraph("<b>Name</b>", ParagraphStyle("tth", fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.white)),
            Paragraph("<b>Registration No.</b>", ParagraphStyle("tth2", fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.white)),
            Paragraph("<b>Name</b>", ParagraphStyle("tth3", fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.white)),
            Paragraph("<b>Registration No.</b>", ParagraphStyle("tth4", fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.white)),
        ]]
        for i in range(0, len(TEAM_MEMBERS), 2):
            n1, id1 = TEAM_MEMBERS[i]
            n2, id2 = TEAM_MEMBERS[i + 1]
            team_data.append([
                Paragraph(n1, ParagraphStyle("tn", fontName="Helvetica", fontSize=8.6, textColor=colors.HexColor("#0F172A"))),
                Paragraph(f"<b>{id1}</b>", ParagraphStyle("tid", fontName="Helvetica-Bold", fontSize=8.6, textColor=colors.HexColor(NAVY))),
                Paragraph(n2, ParagraphStyle("tn2", fontName="Helvetica", fontSize=8.6, textColor=colors.HexColor("#0F172A"))),
                Paragraph(f"<b>{id2}</b>", ParagraphStyle("tid2", fontName="Helvetica-Bold", fontSize=8.6, textColor=colors.HexColor(NAVY))),
            ])
        team_tbl = Table(team_data, colWidths=[content_w * 0.34, content_w * 0.16, content_w * 0.34, content_w * 0.16])
        team_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(ROW_ALT)]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(BORDER)),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(team_tbl)
        story.append(Spacer(1, 0.55 * cm))

        # Front-page headline metrics strip (exact values from blocks/JSON)
        import json
        import pandas as pd
        df_c = pd.read_csv(PROJECT_ROOT / "results" / "classification_test_results.csv").sort_values("test_accuracy", ascending=False)
        df_k = pd.read_csv(PROJECT_ROOT / "results" / "clustering_main_comparison.csv")
        df_ks = pd.read_csv(PROJECT_ROOT / "results" / "clustering_k_sweep.csv")
        c_best = df_c.iloc[0]
        c_cls = df_c[~df_c["model"].str.contains("Keras")].iloc[0]
        c_small = df_c[df_c["test_accuracy"] >= 0.97].sort_values("model_size_kb").iloc[0]
        k_best = df_k.sort_values("ari", ascending=False).iloc[0]
        k_12 = df_ks[(df_ks["algorithm"] == "Spectral") & (df_ks["feature"] == "ae_32") & (df_ks["k"] == 12)].iloc[0]

        kpi_s_val = ParagraphStyle("kpiv", fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=colors.HexColor(NAVY), alignment=TA_CENTER)
        kpi_s_lbl = ParagraphStyle("kpil", fontName="Helvetica", fontSize=7.2, leading=9.2, textColor=colors.HexColor(MUTED), alignment=TA_CENTER)
        kpi_tbl = Table(
            [
                [
                    Paragraph(f"{c_best['test_accuracy']*100:.2f}%", kpi_s_val),
                    Paragraph(f"{c_cls['test_accuracy']*100:.2f}%", kpi_s_val),
                    Paragraph(f"{c_small['model_size_kb']:.1f} KB", kpi_s_val),
                    Paragraph(f"{k_best['ari']:.4f}", kpi_s_val),
                    Paragraph(f"{k_12['ari']:.4f}", kpi_s_val),
                ],
                [
                    Paragraph("Best Test Accuracy<br/>(CNN, img2d)", kpi_s_lbl),
                    Paragraph("Best Classical<br/>(SVM RBF, hog)", kpi_s_lbl),
                    Paragraph(f"Smallest >=97%<br/>(LR, {c_small['test_accuracy']*100:.2f}%)", kpi_s_lbl),
                    Paragraph("Best Main ARI<br/>(Spectral, k=10)", kpi_s_lbl),
                    Paragraph("Best k-Sweep ARI<br/>(Spectral, k=12)", kpi_s_lbl),
                ],
            ],
            colWidths=[content_w / 5.0] * 5,
        )
        kpi_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(ROW_ALT)),
            ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor(BORDER)),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor(BORDER)),
            ("TOPPADDING", (0, 0), (-1, 0), 9),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
            ("TOPPADDING", (0, 1), (-1, 1), 1),
            ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
        ]))
        story.append(kpi_tbl)
        story.append(Spacer(1, 0.55 * cm))

        # Front-page clickable links to EVERY main section!
        story.append(Paragraph("QUICK NAVIGATION TO REPORT SECTIONS", ParagraphStyle("qn", parent=s_cover_course, fontSize=8.8, spaceAfter=6)))
        sec_rows = []
        for i in range(0, len(SECTIONS), 2):
            a1, t1 = SECTIONS[i]
            a2, t2 = SECTIONS[i + 1]
            p1 = known_pages.get(a1, "")
            p2 = known_pages.get(a2, "")
            pg1 = f" (p. {p1})" if p1 else ""
            pg2 = f" (p. {p2})" if p2 else ""
            sec_rows.append([
                Paragraph(f'<a href="#{a1}" color="{LINK_BLUE}"><u>{t1}</u></a><font color="{MUTED}">{pg1}</font>', s_link),
                Paragraph(f'<a href="#{a2}" color="{LINK_BLUE}"><u>{t2}</u></a><font color="{MUTED}">{pg2}</font>', s_link),
            ])
        nav_tbl = Table(sec_rows, colWidths=[content_w * 0.5, content_w * 0.5])
        nav_tbl.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(BORDER)),
            ("LINEBELOW", (0, 0), (-1, -2), 0.35, colors.HexColor("#E2E8F0")),
            ("LINEBEFORE", (1, 0), (1, -1), 0.35, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 6.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ]))
        story.append(nav_tbl)
        story.append(Spacer(1, 0.65 * cm))
        story.append(Paragraph(
            f"Department of Electrical and Electronic Engineering · {SUBMISSION_DATE}",
            ParagraphStyle("footc", parent=s_cover_sub, fontSize=8.8, textColor=colors.HexColor(SLATE)),
        ))

        # ----- PAGE 2: CLICKABLE TABLE OF CONTENTS + LIST OF TABLES & FIGURES -----
        story.append(NextPageTemplate("Body"))
        story.append(PageBreak())
        story.append(_BookmarkAnchor("toc_top", "Table of Contents", level=0))
        story.append(Paragraph("Table of Contents", ParagraphStyle("toch", parent=s_h1, fontSize=14.5, spaceBefore=0, spaceAfter=8)))
        story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor(NAVY), spaceAfter=6))

        toc_rows = []
        for anc, title in SECTIONS:
            pg = known_pages.get(anc, "-")
            toc_rows.append([
                Paragraph(f'<a href="#{anc}" color="{LINK_BLUE}"><u><b>{title}</b></u></a>', s_toc),
                Paragraph(f"<b>{pg}</b>", ParagraphStyle("tocpg", parent=s_toc, alignment=TA_RIGHT)),
            ])
        toc_tbl = Table(toc_rows, colWidths=[content_w * 0.88, content_w * 0.12])
        toc_tbl.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(toc_tbl)
        story.append(Spacer(1, 0.5 * cm))

        # List of Tables (clickable!)
        story.append(Paragraph("List of Tables", ParagraphStyle("lot", parent=s_h2, fontSize=10.5, textColor=colors.HexColor(NAVY), spaceAfter=3)))
        lot_rows = []
        for blk in blocks:
            if blk.kind == "table" and blk.label:
                anc = blk.label.lower().replace(" ", "_")
                pg = known_pages.get(anc, "-")
                short_cap = blk.caption if len(blk.caption) <= 105 else blk.caption[:102] + "..."
                lot_rows.append([
                    Paragraph(f'<a href="#{anc}" color="{LINK_BLUE}"><u>{blk.label}</u></a>: {short_cap}', s_toc_sub),
                    Paragraph(str(pg), ParagraphStyle("lpg", parent=s_toc_sub, alignment=TA_RIGHT, leftIndent=0)),
                ])
        lot_tbl = Table(lot_rows, colWidths=[content_w * 0.90, content_w * 0.10])
        lot_tbl.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8), ("LEFTPADDING", (0, 0), (-1, -1), 2)]))
        story.append(lot_tbl)
        story.append(Spacer(1, 0.4 * cm))

        # List of Figures (clickable!)
        story.append(Paragraph("List of Figures", ParagraphStyle("lof", parent=s_h2, fontSize=10.5, textColor=colors.HexColor(NAVY), spaceAfter=3)))
        lof_rows = []
        for blk in blocks:
            if blk.kind == "figure" and blk.label:
                anc = blk.label.lower().replace(" ", "_")
                pg = known_pages.get(anc, "-")
                short_cap = blk.caption if len(blk.caption) <= 105 else blk.caption[:102] + "..."
                lof_rows.append([
                    Paragraph(f'<a href="#{anc}" color="{LINK_BLUE}"><u>{blk.label}</u></a>: {short_cap}', s_toc_sub),
                    Paragraph(str(pg), ParagraphStyle("fpg", parent=s_toc_sub, alignment=TA_RIGHT, leftIndent=0)),
                ])
        lof_tbl = Table(lof_rows, colWidths=[content_w * 0.90, content_w * 0.10])
        lof_tbl.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8), ("LEFTPADDING", (0, 0), (-1, -1), 2)]))
        story.append(lof_tbl)

        story.append(PageBreak())

        # ----- MAIN BODY BLOCKS -----
        for blk in blocks:
            if blk.kind == "h1":
                if blk.anchor:
                    story.append(_BookmarkAnchor(blk.anchor, blk.text, level=0))
                story.append(Paragraph(blk.text, s_h1))
                story.append(HRFlowable(width="100%", thickness=0.9, color=colors.HexColor(NAVY), spaceAfter=4))
            elif blk.kind == "h2":
                story.append(Paragraph(blk.text, s_h2))
            elif blk.kind == "p":
                story.append(Paragraph(blk.text, s_body))
            elif blk.kind == "bullet":
                story.append(Paragraph(blk.text, s_bullet, bulletText="•"))
            elif blk.kind == "callout":
                ct = Table([[Paragraph(f"<b>{blk.text}</b>", s_callout)]], colWidths=[content_w])
                ct.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(CALLOUT_BG)),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor(CALLOUT_BORDER)),
                    ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#FCD34D")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ]))
                story.append(Spacer(1, 3))
                story.append(ct)
                story.append(Spacer(1, 5))
            elif blk.kind == "table":
                anc = blk.label.lower().replace(" ", "_") if blk.label else ""
                fs = blk.font_size_pt
                hs = ParagraphStyle(f"th_{fs}", fontName="Helvetica-Bold", fontSize=fs, leading=fs + 1.8, textColor=colors.white, alignment=TA_LEFT)
                cs = ParagraphStyle(f"tc_{fs}", fontName="Helvetica", fontSize=fs, leading=fs + 1.7, textColor=colors.HexColor("#1E293B"), alignment=TA_LEFT)
                tdata = [[Paragraph(str(h), hs) for h in blk.headers]]
                for row in blk.rows:
                    tdata.append([Paragraph(str(v), cs) for v in row])
                cw = [content_w * f for f in blk.col_widths_frac] if blk.col_widths_frac else [content_w / len(blk.headers)] * len(blk.headers)
                tbl = Table(tdata, colWidths=cw, repeatRows=1)
                tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(ROW_ALT)]),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor(BORDER)),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3.2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3.2),
                ]))
                elems = []
                if anc:
                    elems.append(_BookmarkAnchor(anc, f"{blk.label}", level=1))
                elems.append(Paragraph(f"<b>{blk.label}:</b> {blk.caption}", s_tcap))
                elems.append(tbl)
                elems.append(Spacer(1, 5))
                story.append(KeepTogether(elems))
            elif blk.kind == "figure" and blk.image_path and blk.image_path.exists():
                anc = blk.label.lower().replace(" ", "_") if blk.label else ""
                with PILImage.open(blk.image_path) as pim:
                    pw, ph = pim.size
                target_w = min(blk.image_width_in * inch, content_w)
                target_h = target_w * (ph / float(pw))
                # Cap height so figures never cause overflow
                max_h = 8.6 * cm
                if target_h > max_h:
                    scale = max_h / target_h
                    target_h *= scale
                    target_w *= scale
                img = Image(str(blk.image_path), width=target_w, height=target_h)
                img.hAlign = "CENTER"
                elems = []
                if anc:
                    elems.append(_BookmarkAnchor(anc, f"{blk.label}", level=1))
                elems.append(img)
                elems.append(Paragraph(f"<b>{blk.label}:</b> {blk.caption}", s_caption))
                story.append(KeepTogether(elems))

        return story

    # Two-pass build for exact TOC page numbers!
    for pass_idx in range(2):
        known = dict(page_map)
        page_map.clear()
        doc = ReportDoc(
            str(out_path),
            pagesize=A4,
            leftMargin=margin_lr,
            rightMargin=margin_lr,
            topMargin=margin_top,
            bottomMargin=margin_bot,
            title=REPORT_TITLE,
            author="EE5130 MNIST Project Group",
            subject="EE5130 Mini Project Technical Report",
        )
        frame_cover = Frame(margin_lr, margin_bot, content_w, page_h - margin_top - margin_bot, id="cover_frame")
        frame_body = Frame(margin_lr, margin_bot, content_w, page_h - margin_top - margin_bot, id="body_frame")
        doc.addPageTemplates([
            PageTemplate(id="Cover", frames=[frame_cover]),
            PageTemplate(id="Body", frames=[frame_body]),
        ])
        doc.build(_build_story(known), canvasmaker=NumberedCanvas)

    return page_map


# ===========================================================================
# DOCX BUILDER (python-docx + native OOXML bookmarks, hyperlinks & PAGE fields)
# ===========================================================================
def _add_bookmark(paragraph, bookmark_name: str, bm_id: int) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bm_id))
    start.set(qn("w:name"), bookmark_name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bm_id))
    paragraph._p.insert(0, start)
    paragraph._p.append(end)


def _add_internal_hyperlink(paragraph, text: str, anchor: str, color_hex: str = "1D4ED8", bold: bool = False, size_pt: float = 9.0) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("w:anchor"), anchor)
    hyperlink.set(qn("w:history"), "1")

    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rColor = OxmlElement("w:color")
    rColor.set(qn("w:val"), color_hex)
    rPr.append(rColor)
    rU = OxmlElement("w:u")
    rU.set(qn("w:val"), "single")
    rPr.append(rU)
    if bold:
        rPr.append(OxmlElement("w:b"))
    rSz = OxmlElement("w:sz")
    rSz.set(qn("w:val"), str(int(size_pt * 2)))
    rPr.append(rSz)
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), "Calibri")
    rFonts.set(qn("w:hAnsi"), "Calibri")
    rPr.append(rFonts)
    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def _add_external_hyperlink(paragraph, text: str, url: str, color_hex: str = "1D4ED8", bold: bool = False, size_pt: float = 10.0) -> None:
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rColor = OxmlElement("w:color")
    rColor.set(qn("w:val"), color_hex)
    rPr.append(rColor)
    rU = OxmlElement("w:u")
    rU.set(qn("w:val"), "single")
    rPr.append(rU)
    if bold:
        rPr.append(OxmlElement("w:b"))
    rSz = OxmlElement("w:sz")
    rSz.set(qn("w:val"), str(int(size_pt * 2)))
    rPr.append(rSz)
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), "Calibri")
    rFonts.set(qn("w:hAnsi"), "Calibri")
    rPr.append(rFonts)
    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def _set_cell_shading(cell, fill_hex: str) -> None:
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table, border_hex: str = "CBD5E1") -> None:
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'</w:tblBorders>'
    )
    table._tbl.tblPr.append(borders)


def _set_cell_margins(cell, top=50, bottom=50, left=70, right=70) -> None:
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'  <w:top w:w="{top}" w:type="dxa"/>'
        f'  <w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'  <w:left w:w="{left}" w:type="dxa"/>'
        f'  <w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    cell._tc.get_or_add_tcPr().append(tcMar)


def _add_page_field(run, field_name: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = f" {field_name} "
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def build_docx(blocks: List[Block], pdf_page_map: Dict[str, int], out_path: Path) -> None:
    import pandas as pd
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt, RGBColor

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(1.6)
    section.right_margin = Cm(1.6)
    section.top_margin = Cm(1.75)
    section.bottom_margin = Cm(1.6)
    section.different_first_page_header_footer = True
    content_w_cm = 21.0 - 3.2  # 17.8 cm

    # Normal style defaults
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.0)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Header & Footer (body pages only)
    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hr = hdr.add_run("EE5130 MNIST Mini Project — Technical Report  |  Supervised Classification & Unsupervised Clustering")
    hr.font.size = Pt(7.5)
    hr.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)

    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = ftr.add_run(f"Platform: {PLATFORM_URL}   |   Page ")
    fr1.font.size = Pt(7.5)
    fr1.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)
    fr_pg = ftr.add_run()
    fr_pg.font.size = Pt(7.5)
    fr_pg.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)
    _add_page_field(fr_pg, "PAGE")
    fr2 = ftr.add_run(" of ")
    fr2.font.size = Pt(7.5)
    fr2.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)
    fr_np = ftr.add_run()
    fr_np.font.size = Pt(7.5)
    fr_np.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)
    _add_page_field(fr_np, "NUMPAGES")

    bm_counter = 1

    # ----- FRONT PAGE -----
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(10)
    rc = p.add_run(COURSE_LABEL.upper())
    rc.bold = True
    rc.font.size = Pt(10)
    rc.font.color.rgb = RGBColor(0x1A, 0x3E, 0x6B)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(12)
    rt = p.add_run(REPORT_TITLE)
    rt.bold = True
    rt.font.size = Pt(20)
    rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    rs = p.add_run("Reproducible Experimental Study · Official MNIST Partition (50,000 Train / 10,000 Val / 10,000 Test) · Fixed Seed 42")
    rs.font.size = Pt(9.5)
    rs.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)

    # Platform hyperlink box
    ptbl = doc.add_table(rows=1, cols=1)
    ptbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(ptbl, "1A3E6B")
    cell = ptbl.cell(0, 0)
    _set_cell_shading(cell, "EAF0F7")
    _set_cell_margins(cell, top=120, bottom=120, left=180, right=180)
    pp = cell.paragraphs[0]
    pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rpl = pp.add_run("Interactive Mini Exhibition Platform:  ")
    rpl.bold = True
    rpl.font.size = Pt(10)
    _add_external_hyperlink(pp, PLATFORM_URL, PLATFORM_URL, bold=True, size_pt=10.0)

    # Team members table
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(22)
    p.paragraph_format.space_after = Pt(6)
    rt_lbl = p.add_run("PROJECT TEAM")
    rt_lbl.bold = True
    rt_lbl.font.size = Pt(9)
    rt_lbl.font.color.rgb = RGBColor(0x1A, 0x3E, 0x6B)

    tt = doc.add_table(rows=4, cols=4)
    tt.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tt, "CBD5E1")
    widths_t = [Cm(content_w_cm * 0.34), Cm(content_w_cm * 0.16), Cm(content_w_cm * 0.34), Cm(content_w_cm * 0.16)]
    headers_t = ["Name", "Registration No.", "Name", "Registration No."]
    for j, h in enumerate(headers_t):
        c = tt.cell(0, j)
        c.width = widths_t[j]
        _set_cell_shading(c, "1A3E6B")
        _set_cell_margins(c, top=80, bottom=80, left=100, right=80)
        pr = c.paragraphs[0]
        rr = pr.add_run(h)
        rr.bold = True
        rr.font.size = Pt(8.5)
        rr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for r_i in range(3):
        n1, id1 = TEAM_MEMBERS[r_i * 2]
        n2, id2 = TEAM_MEMBERS[r_i * 2 + 1]
        bg = "FFFFFF" if r_i % 2 == 0 else "F6F8FB"
        for j, (val, is_id) in enumerate([(n1, False), (id1, True), (n2, False), (id2, True)]):
            c = tt.cell(r_i + 1, j)
            c.width = widths_t[j]
            _set_cell_shading(c, bg)
            _set_cell_margins(c, top=80, bottom=80, left=100, right=80)
            pr = c.paragraphs[0]
            rr = pr.add_run(val)
            rr.font.size = Pt(8.6)
            if is_id:
                rr.bold = True
                rr.font.color.rgb = RGBColor(0x1A, 0x3E, 0x6B)

    # Headline KPI strip
    df_c = pd.read_csv(PROJECT_ROOT / "results" / "classification_test_results.csv").sort_values("test_accuracy", ascending=False)
    df_k = pd.read_csv(PROJECT_ROOT / "results" / "clustering_main_comparison.csv")
    df_ks = pd.read_csv(PROJECT_ROOT / "results" / "clustering_k_sweep.csv")
    c_best = df_c.iloc[0]
    c_cls = df_c[~df_c["model"].str.contains("Keras")].iloc[0]
    c_small = df_c[df_c["test_accuracy"] >= 0.97].sort_values("model_size_kb").iloc[0]
    k_best = df_k.sort_values("ari", ascending=False).iloc[0]
    k_12 = df_ks[(df_ks["algorithm"] == "Spectral") & (df_ks["feature"] == "ae_32") & (df_ks["k"] == 12)].iloc[0]

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(16)
    kt = doc.add_table(rows=2, cols=5)
    kt.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(kt, "CBD5E1")
    kpis = [
        (f"{c_best['test_accuracy']*100:.2f}%", "Best Test Accuracy\n(CNN, img2d)"),
        (f"{c_cls['test_accuracy']*100:.2f}%", "Best Classical\n(SVM RBF, hog)"),
        (f"{c_small['model_size_kb']:.1f} KB", f"Smallest >=97%\n(LR, {c_small['test_accuracy']*100:.2f}%)"),
        (f"{k_best['ari']:.4f}", "Best Main ARI\n(Spectral, k=10)"),
        (f"{k_12['ari']:.4f}", "Best k-Sweep ARI\n(Spectral, k=12)"),
    ]
    for j, (v, l) in enumerate(kpis):
        c0 = kt.cell(0, j)
        c1 = kt.cell(1, j)
        _set_cell_shading(c0, "F6F8FB")
        _set_cell_shading(c1, "F6F8FB")
        _set_cell_margins(c0, top=100, bottom=20, left=50, right=50)
        _set_cell_margins(c1, top=10, bottom=90, left=50, right=50)
        pv = c0.paragraphs[0]
        pv.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rv = pv.add_run(v)
        rv.bold = True
        rv.font.size = Pt(13)
        rv.font.color.rgb = RGBColor(0x1A, 0x3E, 0x6B)
        pl = c1.paragraphs[0]
        pl.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rl = pl.add_run(l)
        rl.font.size = Pt(7.2)
        rl.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)

    # Front-page clickable quick navigation links
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(20)
    p.paragraph_format.space_after = Pt(6)
    rn = p.add_run("QUICK NAVIGATION TO REPORT SECTIONS")
    rn.bold = True
    rn.font.size = Pt(9)
    rn.font.color.rgb = RGBColor(0x1A, 0x3E, 0x6B)

    nt = doc.add_table(rows=4, cols=2)
    nt.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(nt, "CBD5E1")
    for r_i in range(4):
        for c_i in range(2):
            anc, title = SECTIONS[r_i * 2 + c_i]
            cell = nt.cell(r_i, c_i)
            _set_cell_margins(cell, top=80, bottom=80, left=130, right=100)
            pr = cell.paragraphs[0]
            _add_internal_hyperlink(pr, title, anc, size_pt=8.8)
            pg = pdf_page_map.get(anc)
            if pg:
                rp = pr.add_run(f" (p. {pg})")
                rp.font.size = Pt(8.0)
                rp.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(28)
    rf = p.add_run(f"Department of Electrical and Electronic Engineering · {SUBMISSION_DATE}")
    rf.font.size = Pt(8.8)
    rf.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    # ----- PAGE 2: CLICKABLE TABLE OF CONTENTS -----
    doc.add_page_break()
    ph = doc.add_paragraph()
    _add_bookmark(ph, "toc_top", bm_counter)
    bm_counter += 1
    rh = ph.add_run("Table of Contents")
    rh.bold = True
    rh.font.size = Pt(14.5)
    rh.font.color.rgb = RGBColor(0x1A, 0x3E, 0x6B)
    ph.paragraph_format.space_after = Pt(8)

    toc_tbl = doc.add_table(rows=len(SECTIONS), cols=2)
    toc_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(toc_tbl, "E2E8F0")
    for idx, (anc, title) in enumerate(SECTIONS):
        c0 = toc_tbl.cell(idx, 0)
        c1 = toc_tbl.cell(idx, 1)
        _set_cell_margins(c0, top=60, bottom=60, left=60, right=60)
        _set_cell_margins(c1, top=60, bottom=60, left=40, right=60)
        c0.width = Cm(content_w_cm * 0.88)
        c1.width = Cm(content_w_cm * 0.12)
        _add_internal_hyperlink(c0.paragraphs[0], title, anc, bold=True, size_pt=9.0)
        pr = c1.paragraphs[0]
        pr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rpg = pr.add_run(str(pdf_page_map.get(anc, "-")))
        rpg.bold = True
        rpg.font.size = Pt(8.8)

    # List of Tables
    plt_h = doc.add_paragraph()
    plt_h.paragraph_format.space_before = Pt(14)
    plt_h.paragraph_format.space_after = Pt(4)
    rlt = plt_h.add_run("List of Tables")
    rlt.bold = True
    rlt.font.size = Pt(10.5)
    rlt.font.color.rgb = RGBColor(0x1A, 0x3E, 0x6B)
    for blk in blocks:
        if blk.kind == "table" and blk.label:
            anc = blk.label.lower().replace(" ", "_")
            short_cap = blk.caption if len(blk.caption) <= 105 else blk.caption[:102] + "..."
            pr = doc.add_paragraph()
            pr.paragraph_format.space_after = Pt(2)
            _add_internal_hyperlink(pr, blk.label, anc, size_pt=8.0)
            rr = pr.add_run(f": {short_cap}  (p. {pdf_page_map.get(anc, '-')})")
            rr.font.size = Pt(7.8)
            rr.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)

    # List of Figures
    plf_h = doc.add_paragraph()
    plf_h.paragraph_format.space_before = Pt(12)
    plf_h.paragraph_format.space_after = Pt(4)
    rlf = plf_h.add_run("List of Figures")
    rlf.bold = True
    rlf.font.size = Pt(10.5)
    rlf.font.color.rgb = RGBColor(0x1A, 0x3E, 0x6B)
    for blk in blocks:
        if blk.kind == "figure" and blk.label:
            anc = blk.label.lower().replace(" ", "_")
            short_cap = blk.caption if len(blk.caption) <= 105 else blk.caption[:102] + "..."
            pr = doc.add_paragraph()
            pr.paragraph_format.space_after = Pt(2)
            _add_internal_hyperlink(pr, blk.label, anc, size_pt=8.0)
            rr = pr.add_run(f": {short_cap}  (p. {pdf_page_map.get(anc, '-')})")
            rr.font.size = Pt(7.8)
            rr.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)

    doc.add_page_break()

    # ----- BODY BLOCKS (identical to PDF!) -----
    for blk in blocks:
        if blk.kind == "h1":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            if blk.anchor:
                _add_bookmark(p, blk.anchor, bm_counter)
                bm_counter += 1
            r = p.add_run(blk.text)
            r.bold = True
            r.font.size = Pt(13.5)
            r.font.color.rgb = RGBColor(0x1A, 0x3E, 0x6B)
            # Bottom border accent
            pBdr = OxmlElement("w:pBdr")
            b_el = OxmlElement("w:bottom")
            b_el.set(qn("w:val"), "single")
            b_el.set(qn("w:sz"), "8")
            b_el.set(qn("w:space"), "2")
            b_el.set(qn("w:color"), "1A3E6B")
            pBdr.append(b_el)
            p._p.get_or_add_pPr().append(pBdr)
        elif blk.kind == "h2":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(blk.text)
            r.bold = True
            r.font.size = Pt(10.5)
            r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
        elif blk.kind == "p":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(4.5)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(blk.text)
            r.font.size = Pt(8.8)
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        elif blk.kind == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3.0)
            p.paragraph_format.line_spacing = 1.12
            r = p.add_run(blk.text)
            r.font.size = Pt(8.6)
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        elif blk.kind == "callout":
            ct = doc.add_table(rows=1, cols=1)
            ct.alignment = WD_TABLE_ALIGNMENT.CENTER
            _set_table_borders(ct, "FCD34D")
            cell = ct.cell(0, 0)
            _set_cell_shading(cell, "FFF8EC")
            _set_cell_margins(cell, top=90, bottom=90, left=130, right=120)
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_after = Pt(0)
            cr = cp.add_run(blk.text)
            cr.bold = True
            cr.font.size = Pt(8.1)
            cr.font.color.rgb = RGBColor(0x78, 0x35, 0x0F)
            sp = doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(3)
        elif blk.kind == "table":
            pcap = doc.add_paragraph()
            pcap.paragraph_format.space_before = Pt(6)
            pcap.paragraph_format.space_after = Pt(2)
            pcap.paragraph_format.keep_with_next = True
            if blk.label:
                _add_bookmark(pcap, blk.label.lower().replace(" ", "_"), bm_counter)
                bm_counter += 1
            rl = pcap.add_run(f"{blk.label}: ")
            rl.bold = True
            rl.italic = True
            rl.font.size = Pt(7.6)
            rl.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)
            rcap = pcap.add_run(blk.caption)
            rcap.italic = True
            rcap.font.size = Pt(7.5)
            rcap.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)

            tbl = doc.add_table(rows=1 + len(blk.rows), cols=len(blk.headers))
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = False
            _set_table_borders(tbl, "CBD5E1")
            fracs = blk.col_widths_frac if blk.col_widths_frac else [1.0 / len(blk.headers)] * len(blk.headers)
            fs = max(5.6, blk.font_size_pt)
            # Explicit fixed layout & gridCol widths so Word/Google Docs/LibreOffice match PDF proportions
            tblPr = tbl._tbl.tblPr
            tblLayout = OxmlElement("w:tblLayout")
            tblLayout.set(qn("w:type"), "fixed")
            tblPr.append(tblLayout)
            total_twips = int(round(content_w_cm / 2.54 * 1440))
            tblW = OxmlElement("w:tblW")
            tblW.set(qn("w:w"), str(total_twips))
            tblW.set(qn("w:type"), "dxa")
            tblPr.append(tblW)
            old_grid = tbl._tbl.find(qn("w:tblGrid"))
            if old_grid is not None:
                tbl._tbl.remove(old_grid)
            new_grid = OxmlElement("w:tblGrid")
            col_twips = [int(round(total_twips * f)) for f in fracs]
            for tw in col_twips:
                gc = OxmlElement("w:gridCol")
                gc.set(qn("w:w"), str(tw))
                new_grid.append(gc)
            tbl._tbl.insert(1, new_grid)

            # Header row repeat
            trPr = tbl.rows[0]._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:tblHeader"))
            for j, h in enumerate(blk.headers):
                c = tbl.cell(0, j)
                c.width = Cm(content_w_cm * fracs[j])
                _set_cell_shading(c, "1A3E6B")
                _set_cell_margins(c, top=40, bottom=40, left=45, right=45)
                cp = c.paragraphs[0]
                cp.paragraph_format.space_after = Pt(0)
                cr = cp.add_run(str(h))
                cr.bold = True
                cr.font.size = Pt(fs)
                cr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            for ri, row in enumerate(blk.rows):
                rPr_t = tbl.rows[ri + 1]._tr.get_or_add_trPr()
                rPr_t.append(OxmlElement("w:cantSplit"))
                bg = "FFFFFF" if ri % 2 == 0 else "F6F8FB"
                for j, val in enumerate(row):
                    c = tbl.cell(ri + 1, j)
                    c.width = Cm(content_w_cm * fracs[j])
                    _set_cell_shading(c, bg)
                    _set_cell_margins(c, top=32, bottom=32, left=45, right=45)
                    cp = c.paragraphs[0]
                    cp.paragraph_format.space_after = Pt(0)
                    cr = cp.add_run(str(val))
                    cr.font.size = Pt(fs)
                    cr.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

            sp = doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(3)
        elif blk.kind == "figure" and blk.image_path and blk.image_path.exists():
            with PILImage.open(blk.image_path) as pim:
                pw, ph = pim.size
            w_in = min(blk.image_width_in, 6.7)
            h_in = w_in * (ph / float(pw))
            if h_in > 3.35:
                sc = 3.35 / h_in
                h_in *= sc
                w_in *= sc
            pimg = doc.add_paragraph()
            pimg.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pimg.paragraph_format.space_before = Pt(4)
            pimg.paragraph_format.space_after = Pt(2)
            pimg.paragraph_format.keep_with_next = True
            if blk.label:
                _add_bookmark(pimg, blk.label.lower().replace(" ", "_"), bm_counter)
                bm_counter += 1
            pimg.add_run().add_picture(str(blk.image_path), width=Inches(w_in))

            pcap = doc.add_paragraph()
            pcap.paragraph_format.space_after = Pt(6)
            rl = pcap.add_run(f"{blk.label}: ")
            rl.bold = True
            rl.italic = True
            rl.font.size = Pt(7.5)
            rl.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)
            rcap = pcap.add_run(blk.caption)
            rcap.italic = True
            rcap.font.size = Pt(7.5)
            rcap.font.color.rgb = RGBColor(0x5C, 0x6B, 0x7D)

    doc.save(str(out_path))


def main() -> None:
    blocks = build_report_blocks()
    print(f"Loaded {len(blocks)} structured report blocks from saved CSV/JSON.")
    pdf_pages = build_pdf(blocks, PDF_OUT)
    print(f"[OK] Built PDF : {PDF_OUT} ({PDF_OUT.stat().st_size/1024:.1f} KB)")
    build_docx(blocks, pdf_pages, DOCX_OUT)
    print(f"[OK] Built DOCX: {DOCX_OUT} ({DOCX_OUT.stat().st_size/1024:.1f} KB)")
    print("Section page map:", {k: v for k, v in pdf_pages.items() if k.startswith("sec_")})


if __name__ == "__main__":
    main()
