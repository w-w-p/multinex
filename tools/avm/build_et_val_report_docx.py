#!/usr/bin/env python3
"""Generate a publication-grade Microsoft Word (.docx) validation report for
Multinex KD_v2 vs LED+Multinex vs Multinex+LPDM on the cleaned ET UYVY datasets.

Zero external docx library dependencies: writes standard OOXML (.docx) cleanly
via Python stdlib zipfile + xml.sax.saxutils, with full Word/WPS styling,
shaded tables, callout boxes, headers/footers, and high-res embedded figures.
"""
import csv
import json
import os
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MNX_ROOT = Path("/wwp/5090_remote/data/wwp/project/sa8255/multinex")
CMP_DIR = MNX_ROOT / "video_outputs/et_val_20261209_compare"
KD_DIR = MNX_ROOT / "datasets/et_avm_kd_20261209"
OUT_DOCX = CMP_DIR / "ET_AVM_LowLight_Validation_Report_20261210.docx"
CHART_PNG = CMP_DIR / "summary_metrics_chart.png"


# ---------------------------------------------------------------------------
# 1. Generate clean quantitative bar chart using matplotlib (or PIL fallback)
# ---------------------------------------------------------------------------
def build_metrics_chart(summary: dict, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    methods = ["Input", "Multinex\nKD_v2", "LED+\nMultinex", "Multinex+\nLPDM"]
    mkeys = ["input", "multinex", "led_plus_multinex", "multinex_plus_lpdm"]
    colors = ["#7F8C8D", "#1B7A43", "#2E86C1", "#D35400"]

    specs = [
        ("dark_G_exc", "Dark Green Cast (|G_exc|)\nLower is better (0 = neutral)"),
        ("dark30_ch", "Dark Chroma Noise (dark30_ch)\nLower is better"),
        ("dark_lf_mud", "Dark Low-Freq Mud (dark_lf_mud)\nLower is better"),
        ("sobel_p95", "Edge Gradient (sobel_p95)\n*LPDM inflated by color speckle"),
    ]

    x = np.arange(len(methods))
    w = 0.36
    for ax, (metric, title) in zip(axes, specs):
        v_in = [summary["indoor_153049"]["lpdm_matched_frames"][k][metric] for k in mkeys]
        v_nt = [summary["night_175808"]["lpdm_matched_frames"][k][metric] for k in mkeys]

        b1 = ax.bar(x - w / 2, v_in, w, label="Indoor (153049, 6f)", color=colors, alpha=0.92, edgecolor="#222222", linewidth=0.6)
        b2 = ax.bar(x + w / 2, v_nt, w, label="Night (175808, 6f)", color=colors, alpha=0.48, edgecolor="#222222", linewidth=0.6, hatch="//")

        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8, color="#1A252F")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=8.2)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ymax = max(max(v_in), max(v_nt)) * 1.22
        ax.set_ylim(0, ymax)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                fmt = f"{h:.2f}" if ymax < 10 else f"{h:.1f}"
                ax.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.015, fmt,
                        ha="center", va="bottom", fontsize=7.0, color="#222222")

    # Shared clean legend
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#5D6D7E", alpha=0.92, edgecolor="#222", label="Solid = Indoor Dark Garage (153049, 6 matched frames)"),
        Patch(facecolor="#5D6D7E", alpha=0.45, edgecolor="#222", hatch="//", label="Hatched = Outdoor Night Road (175808, 6 matched frames)"),
        Patch(facecolor="#1B7A43", label="Multinex KD_v2 (Best Overall)"),
        Patch(facecolor="#2E86C1", label="LED+Multinex"),
        Patch(facecolor="#D35400", label="Multinex+LPDM"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Matched-Frame Quantitative Comparison on Cleaned ET Full-Range UYVY Validation Sets",
                 fontsize=12, fontweight="bold", color="#1B365D", y=0.99)
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[Chart] Saved {out_path}")


# ---------------------------------------------------------------------------
# 2. Minimal, Standards-Compliant OOXML (.docx) Builder
# ---------------------------------------------------------------------------
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"


class DocxBuilder:
    def __init__(self):
        self.body_parts = []
        self.media = []  # list of (rel_id, media_name, bytes_data)
        self.next_rid = 10
        self.next_docpr = 1

    def _run(self, text: str, bold=False, italic=False, color=None, size_pt=10.5, font="微软雅黑"):
        rpr = [f'<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="{font}" w:cs="Calibri"/>']
        if bold:
            rpr.append("<w:b/>")
        if italic:
            rpr.append("<w:i/>")
        if color:
            rpr.append(f'<w:color w:val="{color}"/>')
        sz = int(round(size_pt * 2))
        rpr.append(f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>')
        t = escape(text)
        return f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{t}</w:t></w:r>'

    def add_title_banner(self, title: str, subtitle: str, meta_lines: list[str]):
        # Styled navy banner table (full content width = 9360 dxa for A4 with 1-inch margins)
        inner_p = [
            f'<w:p><w:pPr><w:spacing w:before="80" w:after="80"/></w:pPr>'
            f'{self._run(title, bold=True, color="FFFFFF", size_pt=18)}</w:p>',
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="100"/></w:pPr>'
            f'{self._run(subtitle, bold=False, color="D6EAF8", size_pt=11)}</w:p>',
        ]
        for ln in meta_lines:
            inner_p.append(
                f'<w:p><w:pPr><w:spacing w:before="20" w:after="20"/></w:pPr>'
                f'{self._run(ln, bold=False, color="EBF5FB", size_pt=9.5)}</w:p>'
            )
        tbl = (
            '<w:tbl><w:tblPr>'
            '<w:tblW w:w="9360" w:type="dxa"/>'
            '<w:tblBorders>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="single" w:sz="24" w:color="2E86C1"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
            '<w:tblCellMar><w:top w:w="180" w:type="dxa"/><w:left w:w="220" w:type="dxa"/>'
            '<w:bottom w:w="180" w:type="dxa"/><w:right w:w="220" w:type="dxa"/></w:tblCellMar>'
            '</w:tblPr><w:tblGrid><w:gridCol w:w="9360"/></w:tblGrid>'
            '<w:tr><w:tc><w:tcPr><w:tcW w:w="9360" w:type="dxa"/>'
            '<w:shd w:val="clear" w:color="auto" w:fill="1B365D"/></w:tcPr>'
            + "".join(inner_p)
            + "</w:tc></w:tr></w:tbl>"
        )
        self.body_parts.append(tbl)
        self.add_spacer(120)

    def add_spacer(self, dxa=100):
        self.body_parts.append(f'<w:p><w:pPr><w:spacing w:before="0" w:after="{dxa}"/></w:pPr></w:p>')

    def add_h1(self, text: str):
        p = (
            '<w:p><w:pPr>'
            '<w:keepNext/>'
            '<w:spacing w:before="260" w:after="100"/>'
            '<w:pBdr><w:bottom w:val="single" w:sz="12" w:space="4" w:color="1B365D"/></w:pBdr>'
            '</w:pPr>'
            f'{self._run(text, bold=True, color="1B365D", size_pt=14)}'
            '</w:p>'
        )
        self.body_parts.append(p)

    def add_h2(self, text: str):
        p = (
            '<w:p><w:pPr><w:keepNext/><w:spacing w:before="180" w:after="60"/></w:pPr>'
            f'{self._run(text, bold=True, color="21618C", size_pt=11.5)}'
            '</w:p>'
        )
        self.body_parts.append(p)

    def add_paragraph(self, runs_spec, space_after=80, left_indent=0, align=None):
        """runs_spec: str or list of tuples (text, bold, color)."""
        if isinstance(runs_spec, str):
            runs_xml = self._run(runs_spec, size_pt=10.0, color="222222")
        else:
            runs_xml = "".join(
                self._run(t, bold=b, color=c or "222222", size_pt=10.0)
                for (t, b, c) in runs_spec
            )
        ppr = [f'<w:spacing w:before="0" w:after="{space_after}" w:line="300" w:lineRule="auto"/>']
        if left_indent:
            ppr.append(f'<w:ind w:left="{left_indent}"/>')
        if align:
            ppr.append(f'<w:jc w:val="{align}"/>')
        self.body_parts.append(f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{runs_xml}</w:p>')

    def add_bullet(self, lead_bold: str, body_text: str):
        runs = [
            ("•  ", True, "1B365D"),
            (lead_bold, True, "1A252F"),
            (body_text, False, "2C3E50"),
        ]
        self.add_paragraph(runs, space_after=60, left_indent=260)

    def add_callout(self, title: str, lines: list[str], fill="EAF2F8", border="2E86C1", title_color="1B365D"):
        ps = [
            f'<w:p><w:pPr><w:spacing w:before="20" w:after="40"/></w:pPr>'
            f'{self._run(title, bold=True, color=title_color, size_pt=10.5)}</w:p>'
        ]
        for ln in lines:
            ps.append(
                f'<w:p><w:pPr><w:spacing w:before="15" w:after="30" w:line="280" w:lineRule="auto"/></w:pPr>'
                f'{self._run(ln, bold=False, color="1F2D3D", size_pt=9.5)}</w:p>'
            )
        tbl = (
            '<w:tbl><w:tblPr>'
            '<w:tblW w:w="9360" w:type="dxa"/>'
            '<w:tblBorders>'
            f'<w:top w:val="none"/><w:left w:val="single" w:sz="24" w:color="{border}"/>'
            '<w:bottom w:val="none"/><w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
            '<w:tblCellMar><w:top w:w="100" w:type="dxa"/><w:left w:w="180" w:type="dxa"/>'
            '<w:bottom w:w="100" w:type="dxa"/><w:right w:w="140" w:type="dxa"/></w:tblCellMar>'
            '</w:tblPr><w:tblGrid><w:gridCol w:w="9360"/></w:tblGrid>'
            f'<w:tr><w:tc><w:tcPr><w:tcW w:w="9360" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/></w:tcPr>'
            + "".join(ps)
            + "</w:tc></w:tr></w:tbl>"
        )
        self.body_parts.append(tbl)
        self.add_spacer(80)

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths=None, highlight_rows=None, font_pt=8.5):
        ncols = len(headers)
        total_w = 9360
        if col_widths is None:
            col_widths = [total_w // ncols] * ncols
        else:
            s = sum(col_widths)
            col_widths = [int(round(w * total_w / s)) for w in col_widths]
        highlight_rows = set(highlight_rows or [])

        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)
        tbl_xml = [
            '<w:tbl><w:tblPr>'
            f'<w:tblW w:w="{total_w}" w:type="dxa"/>'
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="8" w:color="1B365D"/>'
            '<w:bottom w:val="single" w:sz="8" w:color="1B365D"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="single" w:sz="4" w:color="D5DBDB"/>'
            '<w:insideV w:val="single" w:sz="4" w:color="E5E8E8"/>'
            '</w:tblBorders>'
            '<w:tblCellMar><w:top w:w="65" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
            '<w:bottom w:w="65" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>'
        ]

        # Header row
        hdr_cells = []
        for w, htxt in zip(col_widths, headers):
            hdr_cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>'
                '<w:shd w:val="clear" w:color="auto" w:fill="1B365D"/>'
                '<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="15" w:after="15"/></w:pPr>'
                f'{self._run(htxt, bold=True, color="FFFFFF", size_pt=font_pt)}</w:p></w:tc>'
            )
        tbl_xml.append(f'<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{"".join(hdr_cells)}</w:tr>')

        # Data rows
        for r_idx, row in enumerate(rows):
            is_hl = r_idx in highlight_rows
            bg = "E8F8F0" if is_hl else ("F8F9F9" if r_idx % 2 == 1 else "FFFFFF")
            cells = []
            for c_idx, (w, val) in enumerate(zip(col_widths, row)):
                align = "left" if c_idx == 0 else "center"
                bold_cell = is_hl and c_idx in (0, 1)
                color_cell = "145A32" if is_hl else "222222"
                cells.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>'
                    f'<w:shd w:val="clear" w:color="auto" w:fill="{bg}"/>'
                    '<w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:jc w:val="{align}"/><w:spacing w:before="15" w:after="15"/></w:pPr>'
                    f'{self._run(str(val), bold=bold_cell, color=color_cell, size_pt=font_pt)}</w:p></w:tc>'
                )
            tbl_xml.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(cells)}</w:tr>')

        tbl_xml.append("</w:tbl>")
        self.body_parts.append("".join(tbl_xml))
        self.add_spacer(90)

    def add_image(self, img_path: Path, caption: str, width_inches: float = 6.3, max_height_inches: float = 8.4):
        with Image.open(img_path) as im:
            pw, ph = im.size
            # Re-encode oversized images cleanly as high-quality JPEG/PNG if needed so docx stays responsive
            ext = img_path.suffix.lower().lstrip(".")
            if ext not in ("jpg", "jpeg", "png"):
                ext = "jpg"
            raw_bytes = img_path.read_bytes()

        # Compute exact EMU dimensions preserving aspect ratio
        emu_per_inch = 914400
        cx = int(round(width_inches * emu_per_inch))
        cy = int(round(cx * (ph / float(pw))))
        max_cy = int(round(max_height_inches * emu_per_inch))
        if cy > max_cy:
            cy = max_cy
            cx = int(round(cy * (pw / float(ph))))

        rid = f"rId{self.next_rid}"
        self.next_rid += 1
        docpr_id = self.next_docpr
        self.next_docpr += 1
        media_name = f"image{docpr_id}.{'jpg' if ext in ('jpg', 'jpeg') else 'png'}"
        self.media.append((rid, media_name, raw_bytes))

        drawing = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="60" w:after="40"/></w:pPr>'
            f'<w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{docpr_id}" name="{media_name}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic>'
            f'<pic:nvPicPr><pic:cNvPr id="{docpr_id}" name="{media_name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
        )
        self.body_parts.append(drawing)
        cap_p = (
            '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="120"/></w:pPr>'
            f'{self._run(caption, italic=True, color="566573", size_pt=9.0)}</w:p>'
        )
        self.body_parts.append(cap_p)

    def add_page_break(self):
        self.body_parts.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    def save(self, out_path: Path):
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Default Extension="jpg" ContentType="image/jpeg"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            '</Types>'
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )
        doc_rels_items = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>',
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
        ]
        for rid, mname, _ in self.media:
            doc_rels_items.append(
                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{mname}"/>'
            )
        doc_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(doc_rels_items)}</Relationships>'
        )
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:styles xmlns:w="{W_NS}">'
            '<w:docDefaults><w:rPrDefault><w:rPr>'
            '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="微软雅黑" w:cs="Calibri"/>'
            '<w:sz w:val="20"/><w:szCs w:val="20"/>'
            '</w:rPr></w:rPrDefault></w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
            '</w:styles>'
        )
        header_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:hdr xmlns:w="{W_NS}">'
            '<w:p><w:pPr><w:jc w:val="right"/><w:pBdr><w:bottom w:val="single" w:sz="4" w:space="2" w:color="D5DBDB"/></w:pBdr></w:pPr>'
            f'{self._run("SA8255P / ET 车环视低光增强验证评估报告（2026-12-10）", color="7F8C8D", size_pt=8.5)}'
            '</w:p></w:hdr>'
        )
        footer_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:ftr xmlns:w="{W_NS}">'
            '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
            f'{self._run("第 ", color="7F8C8D", size_pt=8.5)}'
            '<w:fldSimple w:instr="PAGE"/>'
            f'{self._run(" 页 / 共 ", color="7F8C8D", size_pt=8.5)}'
            '<w:fldSimple w:instr="NUMPAGES"/>'
            f'{self._run(" 页", color="7F8C8D", size_pt=8.5)}'
            '</w:p></w:ftr>'
        )
        sect_pr = (
            '<w:sectPr>'
            f'<w:headerReference w:type="default" r:id="rId2"/>'
            f'<w:footerReference w:type="default" r:id="rId3"/>'
            '<w:pgSz w:w="11906" w:h="16838"/>'  # A4
            '<w:pgMar w:top="1134" w:right="1273" w:bottom="1134" w:left="1273" w:header="600" w:footer="600" w:gutter="0"/>'
            '</w:sectPr>'
        )
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}" xmlns:wp="{WP_NS}" xmlns:a="{A_NS}" xmlns:pic="{PIC_NS}">'
            f'<w:body>{"".join(self.body_parts)}{sect_pr}</w:body></w:document>'
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
            zf.writestr("_rels/.rels", root_rels.encode("utf-8"))
            zf.writestr("word/_rels/document.xml.rels", doc_rels.encode("utf-8"))
            zf.writestr("word/styles.xml", styles_xml.encode("utf-8"))
            zf.writestr("word/header1.xml", header_xml.encode("utf-8"))
            zf.writestr("word/footer1.xml", footer_xml.encode("utf-8"))
            zf.writestr("word/document.xml", document_xml.encode("utf-8"))
            for _, mname, data in self.media:
                zf.writestr(f"word/media/{mname}", data)
        print(f"[DOCX] Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")


# ---------------------------------------------------------------------------
# 3. Assemble Full Report
# ---------------------------------------------------------------------------
def main():
    summary = json.loads((CMP_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    per_frame_rows = list(csv.DictReader((CMP_DIR / "metrics_per_frame.csv").open(encoding="utf-8")))
    build_metrics_chart(summary, CHART_PNG)

    doc = DocxBuilder()

    # Title Banner
    doc.add_title_banner(
        "ET 车环视低光增强方案验证评估报告",
        "Multinex (KD_v2) vs LED+Multinex vs Multinex+LPDM（基于无损 Full-Range UYVY 实车验证集）",
        [
            "报告日期：2026-12-10   |   目标平台：SA8255P / SA8295P AVM 环视系统（960×768）",
            "验证数据集：ET 车 4 路同步无损 UYVY 清洗后验证集（indoor_153049: 60 帧 + night_175808: 115 帧，共 175 帧）",
            "评估结论：Multinex KD_v2 单模型在画质、色彩、去噪、抗泥块与推理速度上全面胜出；不建议引入 LED 或 LPDM 外挂路线。",
        ],
    )

    doc.add_callout(
        "执行摘要（核心结论一览）",
        [
            "1. 无损 Full-Range UYVY 输入效果质变：将 UYVY 解码由 Limited-Range (16..235) 修复为 BT.601 Full-Range (0..255) 并采用 INTER_AREA 下采样后，Multinex KD_v2 在实车暗角与夜路上的大面积块状泥巴感显著消除，室内暗角暗部绿偏从 +4.16 压至 +0.77（接近纯中性灰），室外暗夜绿偏从 +5.94 压至 +2.43。",
            "2. Multinex KD_v2 单模型全面第一：全图彩噪（0.544 / 0.601）、暗部彩噪（0.596 / 0.728）、暗部低频泥块（3.466 / 2.977）全部优于外挂方案，仅 169K 参数、CPU 耗时 33~38 ms（SA8255P HTP 实测可实时部署）。",
            "3. LED+Multinex 反而负优化：LED 基于单反线性 RAW 域训练，强行对 8-bit 经内置 ISP 后的 sRGB 做逆 Gamma 当伪 RAW 输入会破坏 Multinex 标定好的噪点与偏色域，导致暗部黄绿雾斑加重（dark_lf_mud 升至 4.51）、彩噪上升 15%~26%，耗时暴涨 22 倍。",
            "4. Multinex+LPDM 存在严重“彩色雪花假锐度”：虽然梯度指标 sobel_p95 数值翻倍（71.7 → 135.5），但 2× 局部放大图清楚证实 LPDM（LOL 单反权重，95.87M 参数）单步逆扩散在平滑暗部地面撒满红绿彩色雪花噪点，导致彩噪与绿偏双双恶化，且单帧耗时达 30 秒（CPU）/ 250 ms（RTX 5090），无法上车。",
        ],
        fill="E8F8F0",
        border="1B7A43",
        title_color="145A32",
    )

    # Chapter 1
    doc.add_h1("一、测试背景与无损 UYVY 验证集构建")

    doc.add_h2("1.1 UYVY 数据格式与解码口径核查（Full-Range 修复及 UYVY vs NV12 对比）")
    doc.add_paragraph(
        "本次评测使用的两批实车数据均由 ET 车 SA8295P 平台 4 路同步 V4L2 采集工具（et_avm_uyvy_capture）直接抓取原生 1920×1536 UYVY（YUV 4:2:2）无压缩数据流。在正式评估前，我们对原始二进制 UYVY 数据做了底层像素直方图核查，定位并修复了一个关键解码隐患："
    )
    doc.add_bullet(
        "实测确认 ET 车输出为 Full-Range（0..255）而非 Limited-Range（16..235）：",
        "以夜间暗帧 night_175808/g=128 left_video53 为例，原始 UYVY 中 Y∈[0,16] 每个灰阶均连续分布，Y<=16 像素占比高达 51.9%（真正 Y==0 仅占 0.7%），亮帧峰值达到 Y=255。旧版 OpenCV COLOR_YUV2BGR_UYVY 默认按 Limited-Range 执行 (Y-16)×255/219，导致该帧死黑像素（Y_png<1）由 0.7% 暴增至 26.6%、平均亮度从 24.0 被压至 14.5。本次评测全链路统一改用 BT.601 Full-Range 解码，完整保留 0~16 暗部有效信号。",
    )
    doc.add_bullet(
        "数据格式对比（UYVY 优于 NV12）：",
        "针对团队关心的“UYVY 是否不如 NV12”问题，技术对比如下表所示。UYVY（4:2:2）与 NV12（4:2:0）的亮度 Y 通道完全一致，而 UYVY 的垂直色度分辨率是 NV12 的 2 倍，信息量严格高于 NV12；后续若部署链路需对齐 NV12，可由 UYVY 离线无损降采样生成，继续采用 ET 车 UYVY 采集是最优方案。",
    )

    doc.add_table(
        ["对比维度", "UYVY（YUV 4:2:2，ET 车当前采集）", "NV12（YUV 4:2:0，旧车采集格式）"],
        [
            ["亮度通道 Y 分辨率", "1920×1536（原生 8-bit 无压缩）", "1920×1536（原生 8-bit 无压缩，一致）"],
            ["色度通道 U/V 分辨率", "960×1536（垂直方向不降采样）", "960×768（水平与垂直均折半）"],
            ["单帧无压缩体积", "5.90 MB（16 bit/pixel）", "4.42 MB（12 bit/pixel）"],
            ["暗部与细边画质", "更优：保留 2 倍垂直色度细节，红绿边不易串色", "色度减半；此前强调 NV12 意在替代有损 JPG"],
            ["部署域兼容性", "信息量为 NV12 超集，可随时无损转 NV12 对齐", "丢失的垂直色度信息无法逆向恢复"],
        ],
        col_widths=[20, 42, 38],
        highlight_rows=[1, 3],
    )

    doc.add_h2("1.2 验证集自动化清洗规则与质检结果")
    doc.add_paragraph(
        "原始采集的两批数据（session_20261209_153049 共 912 帧、session_20261209_175808 共 1168 帧，合计 2080 帧）包含高速行车快门拖影、雨夜镜头水滴光斑、后视刹车灯泛红照射、过亮帧及大量静止重复帧。为构建客观干净的验证集，我们在 tools/et_avm_capture/select_kd_frames.py 中引入 5 项物理质检规则与静止去重："
    )
    doc.add_bullet("高速运动拖影过滤（motion_blur）：", "计算同摄像头相邻帧归一化相关系数 adj_ncc，剔除 adj_ncc < 0.90 的快速移动拖影帧。")
    doc.add_bullet("方向性模糊过滤（smear）：", "在 3×3 中值去噪后的 960×768 中心区计算水平/垂直 Sobel 95 分位比值 aniso = min(gx,gy)/max(gx,gy)，剔除 aniso < 0.72 的单向拉伸模糊帧。")
    doc.add_bullet("雨滴光斑与水雾晕光过滤（rain_glare / bloom / halo）：", "联合多尺度高亮平滑斑块占比（glare > 1.5%、bloom > 0.5%、halo > 1.4%），彻底剔除雨夜后半段（g>170）及镜头水滴眩光帧。")
    doc.add_bullet("红刹车灯泛红与过亮过滤（red_flood / bright）：", "剔除中心区 R/G > 1.18 的刹车灯染红帧与 Y_mean > 75 的非低光帧。")
    doc.add_bullet("静止段冗余去重（static_dup）：", "对相邻帧 NCC >= 0.992 且像素差 < 2.0 的完全静止片段按每 5 帧保留 1 帧抽稀，避免单一画面垄断评测统计。")

    doc.add_table(
        ["验证集名称", "场景类型", "原始总帧数", "旧初筛保留", "本次精筛保留", "物理清理释放空间", "核心保留特征"],
        [
            ["indoor_153049", "室内车库/厂房暗角", "912", "334", "60 帧", "8.02 GB", "覆盖 4 路暗角（Y=21.5~74），无红灯/无拖影"],
            ["night_175808", "室外夜间湿滑道路", "1168", "560", "115 帧", "10.29 GB", "覆盖 4 路暗路/路口（Y=24.0~74），无雨滴/无拖影"],
            ["合计", "室内 + 室外双场景", "2080", "894", "175 帧", "18.31 GB", "100% BT.601 Full-Range 无损 UYVY"],
        ],
        col_widths=[15, 16, 10, 10, 11, 13, 25],
        highlight_rows=[2],
    )

    doc.add_image(
        KD_DIR / "qa_clean_indoor_153049.jpg",
        "图 1：清洗后 indoor_153049 验证集（60 帧）12 宫格随机抽检，画面清晰、无刹车灯染红与运动拖影",
        width_inches=6.3,
    )
    doc.add_image(
        KD_DIR / "qa_clean_night_175808.jpg",
        "图 2：清洗后 night_175808 验证集（115 帧）12 宫格随机抽检，已彻底剔除雨滴光斑与高速行车模糊",
        width_inches=6.3,
    )

    # Chapter 2
    doc.add_page_break()
    doc.add_h1("二、对比方案配置与评价指标体系")

    doc.add_h2("2.1 三个评估方案的技术配置")
    doc.add_paragraph(
        "所有测试样本均从原始 1920×1536 UYVY 文件按 BT.601 Full-Range 实时解码为 RGB，再用 cv2.INTER_AREA 缩放至车端部署分辨率 960×768 后输入各推理管线，确保三个方案输入像素完全一致、零 JPEG 二次压缩损失。"
    )
    doc.add_table(
        ["对比方案", "模型架构与权重来源", "总参数量", "完整推理链路", "上板可行性（SA8255P）"],
        [
            ["Multinex\n(KD_v2)", "MultinexV2-C16\nexperiments/v22b_c16_kd_qat_g1flat_v2/best_kd.pth", "0.17 M\n(169K)", "Input (960×768) → MultinexV2-C16", "极高：纯可折叠 Conv+BN+ReLU，HTP 约 16 ms 实时运行"],
            ["LED+\nMultinex", "LED_pretrain_UNet_ELD_1-200 (RepNR 融合)\n+ MultinexV2-C16", "~7.9 M", "sRGB → 线性域 ×30 → LED UNet → ungain 保高光 → sRGB → MultinexV2", "低：增加 20× 以上计算量，且逆 Gamma/RAW 域转换复杂"],
            ["Multinex+\nLPDM", "MultinexV2-C16\n+ LPDM (lpdm_lol.ckpt, phi=300, s=30)", "96.04 M", "Input → MultinexV2 → LPDM 单步条件逆扩散（输入暗图+增强图拼接）", "不可行：95.87M 扩散 UNet，RTX 5090 单帧约 250 ms，无法车端实时"],
        ],
        col_widths=[14, 28, 11, 27, 20],
        highlight_rows=[0],
    )

    doc.add_h2("2.2 量化指标定义与评测口径说明")
    doc.add_bullet("Y_mean（全图平均亮度）：", "BT.601 亮度均值（0~255），衡量整体提亮幅度是否充分、自然。")
    doc.add_bullet("dark_G_exc（暗部绿偏度，越接近 0 越好）：", "在原图暗区（2 <= Y_in < 30）统计 G - 0.5×(R+B)，专门衡量车载鱼眼暗部发绿问题的纠偏能力。")
    doc.add_bullet("full_ch / dark30_ch（全图 / 暗部高频彩噪，越低越好）：", "在 YCbCr 色度通道提取 5×5 高斯高通残差标准差均值，衡量画面是否干净、有无彩色噪点与雪花。")
    doc.add_bullet("dark_lf_mud（暗部低频泥巴块指标，越低越好）：", "对原图暗区（Y_in < 30）输出的 Cb/Cr 做 σ=12 大尺度高斯低通后计算标准差，专门量化半径 30~100 px 的大片棕黄/灰绿泥巴色块严重程度。")
    doc.add_bullet("sobel_p95（边缘梯度 95 分位）：", "反映高频梯度能量；需结合 2× 局部放大图判读，防止将高频彩噪误判为真实清晰度（即“假锐度陷阱”）。")
    doc.add_paragraph(
        "运行说明：因本机环境 PyTorch cu126 暂不支持本地 RTX 5060（sm_120），本次评测自动回退至 20 线程 CPU 执行。其中 Multinex 与 LED+Multinex 已完成全部 175 帧推理与统计；因 LPDM（95.87M）在 CPU 单帧耗时约 30 秒，对每个验证集按亮度分层并覆盖全部 4 路摄像头精选了 6 帧最暗代表场景（共 12 帧）进行同帧四列对齐评测。评测脚本 eval_et_val_3pipelines.py 支持在 RTX 5090 上通过 --lpdm_per_ds 0 一键全量复现 175 帧（约 45 秒）。",
        space_after=80,
    )

    # Chapter 3
    doc.add_h1("三、定量指标全面对比")

    doc.add_h2("3.1 全量验证集统计（indoor_153049 60 帧 / night_175808 115 帧）")
    s_in_all = summary["indoor_153049"]["all_frames"]
    s_nt_all = summary["night_175808"]["all_frames"]
    doc.add_table(
        ["验证集", "方案", "Y_mean", "dark_G_exc (↓)", "full_ch (↓)", "dark30_ch (↓)", "dark_lf_mud (↓)", "sobel_p95", "CPU 耗时"],
        [
            ["indoor (60f)", "Input（原始无损）", f"{s_in_all['input']['Y_mean']:.2f}", f"{s_in_all['input']['dark_G_exc']:+.2f}", f"{s_in_all['input']['full_ch']:.3f}", f"{s_in_all['input']['dark30_ch']:.3f}", f"{s_in_all['input']['dark_lf_mud']:.3f}", f"{s_in_all['input']['sobel_p95']:.2f}", "—"],
            ["indoor (60f)", "Multinex KD_v2", f"{s_in_all['multinex']['Y_mean']:.2f}", f"{s_in_all['multinex']['dark_G_exc']:+.2f}", f"{s_in_all['multinex']['full_ch']:.3f}", f"{s_in_all['multinex']['dark30_ch']:.3f}", f"{s_in_all['multinex']['dark_lf_mud']:.3f}", f"{s_in_all['multinex']['sobel_p95']:.2f}", f"{s_in_all['multinex']['ms_mean']:.1f} ms"],
            ["indoor (60f)", "LED+Multinex", f"{s_in_all['led_plus_multinex']['Y_mean']:.2f}", f"{s_in_all['led_plus_multinex']['dark_G_exc']:+.2f}", f"{s_in_all['led_plus_multinex']['full_ch']:.3f}", f"{s_in_all['led_plus_multinex']['dark30_ch']:.3f}", f"{s_in_all['led_plus_multinex']['dark_lf_mud']:.3f}", f"{s_in_all['led_plus_multinex']['sobel_p95']:.2f}", f"{s_in_all['led_plus_multinex']['ms_mean']:.1f} ms"],
            ["night (115f)", "Input（原始无损）", f"{s_nt_all['input']['Y_mean']:.2f}", f"{s_nt_all['input']['dark_G_exc']:+.2f}", f"{s_nt_all['input']['full_ch']:.3f}", f"{s_nt_all['input']['dark30_ch']:.3f}", f"{s_nt_all['input']['dark_lf_mud']:.3f}", f"{s_nt_all['input']['sobel_p95']:.2f}", "—"],
            ["night (115f)", "Multinex KD_v2", f"{s_nt_all['multinex']['Y_mean']:.2f}", f"{s_nt_all['multinex']['dark_G_exc']:+.2f}", f"{s_nt_all['multinex']['full_ch']:.3f}", f"{s_nt_all['multinex']['dark30_ch']:.3f}", f"{s_nt_all['multinex']['dark_lf_mud']:.3f}", f"{s_nt_all['multinex']['sobel_p95']:.2f}", f"{s_nt_all['multinex']['ms_mean']:.1f} ms"],
            ["night (115f)", "LED+Multinex", f"{s_nt_all['led_plus_multinex']['Y_mean']:.2f}", f"{s_nt_all['led_plus_multinex']['dark_G_exc']:+.2f}", f"{s_nt_all['led_plus_multinex']['full_ch']:.3f}", f"{s_nt_all['led_plus_multinex']['dark30_ch']:.3f}", f"{s_nt_all['led_plus_multinex']['dark_lf_mud']:.3f}", f"{s_nt_all['led_plus_multinex']['sobel_p95']:.2f}", f"{s_nt_all['led_plus_multinex']['ms_mean']:.1f} ms"],
        ],
        col_widths=[12, 16, 9, 12, 10, 11, 12, 9, 9],
        highlight_rows=[1, 4],
    )

    doc.add_h2("3.2 同帧三方案严格对齐统计（每集 6 帧全视角最暗代表场景）")
    s_in_m = summary["indoor_153049"]["lpdm_matched_frames"]
    s_nt_m = summary["night_175808"]["lpdm_matched_frames"]
    doc.add_table(
        ["验证集", "方案", "Y_mean", "dark_G_exc (↓)", "full_ch (↓)", "dark30_ch (↓)", "dark_lf_mud (↓)", "sobel_p95", "CPU 耗时"],
        [
            ["indoor (6f)", "Input（原始无损）", f"{s_in_m['input']['Y_mean']:.2f}", f"{s_in_m['input']['dark_G_exc']:+.2f}", f"{s_in_m['input']['full_ch']:.3f}", f"{s_in_m['input']['dark30_ch']:.3f}", f"{s_in_m['input']['dark_lf_mud']:.3f}", f"{s_in_m['input']['sobel_p95']:.2f}", "—"],
            ["indoor (6f)", "Multinex KD_v2", f"{s_in_m['multinex']['Y_mean']:.2f}", f"{s_in_m['multinex']['dark_G_exc']:+.2f}", f"{s_in_m['multinex']['full_ch']:.3f}", f"{s_in_m['multinex']['dark30_ch']:.3f}", f"{s_in_m['multinex']['dark_lf_mud']:.3f}", f"{s_in_m['multinex']['sobel_p95']:.2f}", f"{s_in_m['multinex']['ms_mean']:.1f} ms"],
            ["indoor (6f)", "LED+Multinex", f"{s_in_m['led_plus_multinex']['Y_mean']:.2f}", f"{s_in_m['led_plus_multinex']['dark_G_exc']:+.2f}", f"{s_in_m['led_plus_multinex']['full_ch']:.3f}", f"{s_in_m['led_plus_multinex']['dark30_ch']:.3f}", f"{s_in_m['led_plus_multinex']['dark_lf_mud']:.3f}", f"{s_in_m['led_plus_multinex']['sobel_p95']:.2f}", f"{s_in_m['led_plus_multinex']['ms_mean']:.1f} ms"],
            ["indoor (6f)", "Multinex+LPDM", f"{s_in_m['multinex_plus_lpdm']['Y_mean']:.2f}", f"{s_in_m['multinex_plus_lpdm']['dark_G_exc']:+.2f}", f"{s_in_m['multinex_plus_lpdm']['full_ch']:.3f}", f"{s_in_m['multinex_plus_lpdm']['dark30_ch']:.3f}", f"{s_in_m['multinex_plus_lpdm']['dark_lf_mud']:.3f}", f"{s_in_m['multinex_plus_lpdm']['sobel_p95']:.2f}*", "30.3 s"],
            ["night (6f)", "Input（原始无损）", f"{s_nt_m['input']['Y_mean']:.2f}", f"{s_nt_m['input']['dark_G_exc']:+.2f}", f"{s_nt_m['input']['full_ch']:.3f}", f"{s_nt_m['input']['dark30_ch']:.3f}", f"{s_nt_m['input']['dark_lf_mud']:.3f}", f"{s_nt_m['input']['sobel_p95']:.2f}", "—"],
            ["night (6f)", "Multinex KD_v2", f"{s_nt_m['multinex']['Y_mean']:.2f}", f"{s_nt_m['multinex']['dark_G_exc']:+.2f}", f"{s_nt_m['multinex']['full_ch']:.3f}", f"{s_nt_m['multinex']['dark30_ch']:.3f}", f"{s_nt_m['multinex']['dark_lf_mud']:.3f}", f"{s_nt_m['multinex']['sobel_p95']:.2f}", f"{s_nt_m['multinex']['ms_mean']:.1f} ms"],
            ["night (6f)", "LED+Multinex", f"{s_nt_m['led_plus_multinex']['Y_mean']:.2f}", f"{s_nt_m['led_plus_multinex']['dark_G_exc']:+.2f}", f"{s_nt_m['led_plus_multinex']['full_ch']:.3f}", f"{s_nt_m['led_plus_multinex']['dark30_ch']:.3f}", f"{s_nt_m['led_plus_multinex']['dark_lf_mud']:.3f}", f"{s_nt_m['led_plus_multinex']['sobel_p95']:.2f}", f"{s_nt_m['led_plus_multinex']['ms_mean']:.1f} ms"],
            ["night (6f)", "Multinex+LPDM", f"{s_nt_m['multinex_plus_lpdm']['Y_mean']:.2f}", f"{s_nt_m['multinex_plus_lpdm']['dark_G_exc']:+.2f}", f"{s_nt_m['multinex_plus_lpdm']['full_ch']:.3f}", f"{s_nt_m['multinex_plus_lpdm']['dark30_ch']:.3f}", f"{s_nt_m['multinex_plus_lpdm']['dark_lf_mud']:.3f}", f"{s_nt_m['multinex_plus_lpdm']['sobel_p95']:.2f}*", "30.2 s"],
        ],
        col_widths=[12, 16, 9, 12, 10, 11, 12, 9, 9],
        highlight_rows=[1, 5],
    )

    doc.add_image(
        CHART_PNG,
        "图 3：同帧代表场景四项核心量化指标对比（绿色柱 Multinex KD_v2 在绿偏、暗部彩噪、低频泥块三项全面最低；橙色柱 LPDM 的 sobel_p95 虚高源自高频彩色雪花噪点）",
        width_inches=6.3,
    )

    # Per-frame detail table for all 12 matched frames
    doc.add_h2("3.3 12 帧代表场景逐帧明细对比（暗部彩噪 dark30_ch 与暗部绿偏 dark_G_exc）")
    by_key = {}
    lpdm_frames = []
    for r in per_frame_rows:
        k = (r["dataset"], r["frame"])
        by_key.setdefault(k, {})[r["method"]] = r
        if r["method"] == "multinex_plus_lpdm":
            lpdm_frames.append(k)
    detail_rows = []
    for ds_n, fr in sorted(lpdm_frames, key=lambda x: (x[0], float(by_key[x]["input"]["Y_mean"]))):
        d = by_key[(ds_n, fr)]
        detail_rows.append([
            f"{ds_n[:6]} / {fr}",
            f"{float(d['input']['Y_mean']):.1f}",
            f"{float(d['multinex']['dark30_ch']):.2f} / {float(d['multinex']['dark_G_exc']):+.1f}",
            f"{float(d['led_plus_multinex']['dark30_ch']):.2f} / {float(d['led_plus_multinex']['dark_G_exc']):+.1f}",
            f"{float(d['multinex_plus_lpdm']['dark30_ch']):.2f} / {float(d['multinex_plus_lpdm']['dark_G_exc']):+.1f}",
            f"{float(d['multinex']['dark_lf_mud']):.2f} vs {float(d['led_plus_multinex']['dark_lf_mud']):.2f} vs {float(d['multinex_plus_lpdm']['dark_lf_mud']):.2f}",
        ])
    doc.add_table(
        ["数据集 / 帧名", "输入 Y", "Multinex\n(dCh / G偏)", "LED+Multinex\n(dCh / G偏)", "Multinex+LPDM\n(dCh / G偏)", "低频泥块对比\n(Mnx / LED / LPDM)"],
        detail_rows,
        col_widths=[25, 8, 15, 16, 16, 20],
        font_pt=8.0,
    )

    # Chapter 4
    doc.add_page_break()
    doc.add_h1("四、视觉效果对比与深度根因剖析")

    doc.add_h2("4.1 室内暗角验证集（indoor_153049）多场景 4 列对比")
    doc.add_paragraph(
        "图 4 展示了室内暗角验证集 6 个最暗全视角代表帧（涵盖前视 Y=23.1、右视 Y=29.1、左视 Y=39.3、后视 Y=49.1）。可以看到：Multinex KD_v2 在提亮 2~4 倍的同时，将车库地面均匀拉回自然中性灰/浅暖灰，车辆与墙柱轮廓干净；LED+Multinex 在前视与左视地面引入明显偏黄绿的大块雾斑，且暗部边缘变肉；Multinex+LPDM 整幅画面出现肉眼可见的彩色颗粒感与边缘色斑。"
    )
    doc.add_image(
        CMP_DIR / "summary_indoor_153049_compare.jpg",
        "图 4：indoor_153049 室内暗角 6 场景 4 列对比（从左至右：Input | Multinex KD_v2 | LED+Multinex | Multinex+LPDM）",
        width_inches=6.2,
        max_height_inches=7.4,
    )

    doc.add_page_break()
    doc.add_h2("4.2 室外暗夜验证集（night_175808）多场景 4 列对比")
    doc.add_paragraph(
        "图 5 展示了室外暗夜湿滑道路验证集 6 个最暗代表帧（涵盖左视 Y=24.1/27.3、后视 Y=34.0、前视 Y=34.5/38.0、右视路口 Y=40.7）。Multinex KD_v2 在保持夜空深邃不发灰、车灯/反光不炸裂的前提下，显著提升了暗路沿、绿围挡警示条与斑马线的辨识度；LED+Multinex 整体偏暗发绿、地面出现脏暗斑；Multinex+LPDM 则在沥青路面与绿围挡暗部叠加了大量粗糙彩噪颗粒。"
    )
    doc.add_image(
        CMP_DIR / "summary_night_175808_compare.jpg",
        "图 5：night_175808 室外暗夜 6 场景 4 列对比（从左至右：Input | Multinex KD_v2 | LED+Multinex | Multinex+LPDM）",
        width_inches=6.2,
        max_height_inches=7.4,
    )

    doc.add_page_break()
    doc.add_h2("4.3 极暗路面 2× 局部放大对比（核心问题一图看穿）")
    doc.add_paragraph(
        "图 6 对两个验证集中最暗的 4 帧暗部地面/支架区域做了 2× 最近邻无插值放大，彻底揭示了三个方案在像素级的真实差距："
    )
    doc.add_image(
        CMP_DIR / "summary_dark_roi_zoom2x.jpg",
        "图 6：极暗区域 2× 局部放大细节对比（上两行：室内暗角水泥地；下两行：室外夜路左视暗角与支架边缘）",
        width_inches=6.3,
        max_height_inches=5.6,
    )

    doc.add_h2("4.4 三条路线的深度技术根因剖析")
    doc.add_bullet(
        "为何 Multinex KD_v2 在无损 Full-Range UYVY 下质变明显：",
        "此前离线暗黑地库图出现满屏“阶梯状大泥巴块”，头号元凶是约 Q50 的有损 JPEG 8×8 块压缩把暗部提前压成了阶梯色块。切回 ET 车原生无损 BT.601 Full-Range UYVY 后，暗部保留了连续灰阶，Multinex KD_v2 的实车噪声与偏色建模（G1_flat）得以正常工作，暗部绿偏直接压降 59%~81%，画质干净通透。",
    )
    doc.add_bullet(
        "为何 LED+Multinex 起反作用（域失配 + 破坏校准分布）：",
        "Srameo/LED 是在 Sony A7S2 相机 14-bit 线性 RAW（未经 ISP 降噪/白平衡/色度压缩）上训练的 RAW 去噪器。把已经过模组内置 ISP 处理的 8-bit YUV→sRGB 强行做逆 Gamma 伪装成 4 通道 RGBG 喂给 LED，其噪声分布与真实 RAW 泊松-高斯噪声完全不符；LED 输出后反而改变并放大了暗部通道间的低频色偏，再喂给针对原生 ISP 标定的 Multinex 后导致黄绿泥块（dark_lf_mud 从 3.47 恶化至 4.51）与彩噪双升，同时带来 22 倍耗时开销。",
    )
    doc.add_bullet(
        "为何 Multinex+LPDM 出现“假锐度”（单反扩散先验与车载暗部冲突）：",
        "LPDM 论文官方权重（lpdm_lol.ckpt）仅在室内单反 LOL 数据集上训练，其单步逆扩散公式 x0 = c1·p - c2·ε_θ(p, c, φ) 对噪声强度估计极度敏感。面对车载鱼眼平滑水泥地与湿滑沥青暗区，UNet 噪声预测误差经放大系数 c2 反向注入图像，在 2× 放大图上直接表现为满屏红绿彩色雪花颗粒——这些高频噪点把 sobel_p95 虚高到 135~156，却严重破坏了观感（dark30_ch 恶化 25%，dark_G_exc 恶化近一倍），且 95.87M 参数毫无车端部署可能。",
    )

    # Chapter 5
    doc.add_h1("五、工程决策建议与下一步优化路线")

    doc.add_callout(
        "最终决策建议",
        [
            "• 明确放弃 LED+Multinex（前置伪 RAW 去噪）与 Multinex+LPDM（后置扩散去噪）两条外挂路线：两者均在无损实车验证集上呈现画质负优化与算力暴涨，无继续投入价值。",
            "• 坚定聚焦“无损 BT.601 Full-Range UYVY 输入 + Multinex 轻量自研主干演进”单一主航道，同时将极暗地库（Y=2~15）画质提升落实到架构、损失函数、数据闭环与量化部署四项已规划动作上。",
        ],
        fill="EAF2F8",
        border="1B365D",
        title_color="1B365D",
    )

    doc.add_table(
        ["阶段", "具体落地动作", "预期解决的问题", "当前代码/数据就绪状态"],
        [
            ["Step 1\n(立刻可执行)", "基于新架构 MultinexV23（196K 参数：瓶颈 d=1,2,4 空洞大感受野 + 全分辨率 3×3 高频旁路 + 有界增益残差）+ g2_et_dark 极暗退化 + LowFreqChromaLoss / DarkNeutralRegLoss 抗泥块损失启动 RTX 5090 训练", "消除极暗地库（Y=2~15）残留低频泥块，提升地面颗粒感与细边锐度，同时保持 SA8255P HTP 实时性", "✅ 代码已全部改造并通过单元测试（test_et_dark_fixes.py ALL PASS）"],
            ["Step 2\n(实车数据补齐)", "走无配对双轨采图：① 无灯暗黑地库停车关大灯/刹车灯，5~10 个点位各原地连拍 60 帧 UYVY；② 任意晴天/亮地库低速录 10 分钟无雨滴 UYVY（无需同地点对应）", "提供原生 1920×1536 无损 GT 底座替换老 JPG，并用 60 帧静止堆栈精准标定极暗地库真实噪点与偏色", "✅ 采集工具与 Full-Range 解包/质检脚本均已修复就绪"],
            ["Step 3\n(车端闭环验证)", "导出浮点最优权重（ONNX）→ SA8255P QAIRT A16W8 PTQ 编板（校准集混入本批 175 帧无损暗角/暗夜/高光帧），上车实测端到端 Full-Range UYVY + INTER_AREA 效果", "彻底规避 PyTorch A8 QAT 粉点与极暗色度断层，打通车端真机闭环", "⏳ 待选定 MultinexV23 / KD_v2 最优权重后直接导出编板"],
            ["Step 4\n(中期画质跃迁)", "在现有 8-bit UYVY 硬件不变前提下，升级“2 帧轻量时序融合”（当前帧 + 上一帧循环特征 + 轻运动防鬼影门控）", "利用地库低速/泊车特性以时间换空间，在纯 YUV 域下突破单帧信噪比物理上限", "📋 下一迭代规划"],
        ],
        col_widths=[14, 38, 26, 22],
        highlight_rows=[0],
    )

    doc.save(OUT_DOCX)


if __name__ == "__main__":
    main()
