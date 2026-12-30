"""Turn pandoc's default reference.docx into a conference-chapter style and post-process the output."""
import subprocess

import pypandoc
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

FONT = "Times New Roman"


def reference(path):
    pandoc = pypandoc.get_pandoc_path()
    blob = subprocess.run([pandoc, "--print-default-data-file", "reference.docx"], capture_output=True,
                          check=True).stdout
    open(path, "wb").write(blob)
    doc = Document(path)
    sizes = {"Normal": 11, "Body Text": 11, "First Paragraph": 11, "Title": 16, "Author": 11, "Date": 10,
             "Heading 1": 13, "Heading 2": 11.5, "Heading 3": 11, "Caption": 9.5, "Table Caption": 9.5,
             "Image Caption": 9.5, "Compact": 9, "Abstract": 10, "Abstract Title": 11, "Bibliography": 10}
    for style in doc.styles:
        if style.type != 1:
            continue
        f = style.font
        f.name = FONT
        rpr = style.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.insert(0, fonts)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(a), FONT)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            fonts.attrib.pop(qn(a), None)
        f.color.rgb = RGBColor(0, 0, 0)
        if style.name in sizes:
            f.size = Pt(sizes[style.name])
    for name in ("Body Text", "First Paragraph"):
        if name in [s.name for s in doc.styles]:
            pf = doc.styles[name].paragraph_format
            pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(6), 1.08
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    doc.save(path)


def _border(tag, val, sz=8):
    e = OxmlElement(f"w:{tag}")
    e.set(qn("w:val"), val)
    e.set(qn("w:sz"), str(sz))
    e.set(qn("w:color"), "000000")
    return e


def fit_columns(t, total_mm=165):
    """Column widths proportional to the longest cell text (bounded), so numbers do not wrap."""
    n = len(t.columns)
    longest = [max(len(r.cells[j].text) for r in t.rows) for j in range(n)]
    weight = [min(max(w, 9), 34) for w in longest]
    widths = [Mm(total_mm * w / sum(weight)) for w in weight]
    t.autofit = False
    grid = t._tbl.tblGrid.findall(qn("w:gridCol"))
    for j in range(n):
        grid[j].set(qn("w:w"), str(int(widths[j] / 635)))
        for c in t.columns[j].cells:
            c.width = widths[j]


def postprocess(path):
    doc = Document(path)
    for s in doc.sections:
        s.page_width, s.page_height = Mm(210), Mm(297)
        s.left_margin = s.right_margin = Mm(22)
        s.top_margin = s.bottom_margin = Mm(22)
        p = s.footer.paragraphs[0] if s.footer.paragraphs else s.footer.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        p._p.append(fld)
    for t in doc.tables:                                   # three-line academic tables
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        fit_columns(t)
        tblPr = t._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for tag, val in [("top", "single"), ("left", "nil"), ("bottom", "single"), ("right", "nil"),
                         ("insideH", "nil"), ("insideV", "nil")]:
            borders.append(_border(tag, val, 10))
        tblPr.append(borders)
        for cell in t.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            b = OxmlElement("w:tcBorders")
            b.append(_border("bottom", "single", 6))
            tcPr.append(b)
        trPr = t.rows[0]._tr.get_or_add_trPr()
        hdr = OxmlElement("w:tblHeader")
        trPr.append(hdr)
        for i, row in enumerate(t.rows):
            cs = OxmlElement("w:cantSplit")
            row._tr.get_or_add_trPr().append(cs)
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.keep_with_next = i < len(t.rows) - 1
                    for r in p.runs:
                        r.font.size = Pt(8.5)
    for p in doc.paragraphs:
        if p.style.name in ("Table Caption",):
            p.paragraph_format.keep_with_next = True
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
        if p.style.name in ("Title", "Author", "Date"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.save(path)
