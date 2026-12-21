from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from docx import Document

SOURCE = Path(r"C:\Users\vishu\Downloads\synopsys format.docx")
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
W = "{" + NS["w"] + "}"


def text(element):
    return "".join(node.text or "" for node in element.findall(".//w:t", NS))


with ZipFile(SOURCE) as archive:
    document = ET.fromstring(archive.read("word/document.xml"))
    body = document.find("w:body", NS)
    for index, child in enumerate(list(body)):
        tag = child.tag.rsplit("}", 1)[-1]
        print(f"{index:03d} {tag}")
        if tag == "p":
            ppr = child.find("w:pPr", NS)
            pstyle = ppr.find("w:pStyle", NS) if ppr is not None else None
            style = pstyle.get(W + "val") if pstyle is not None else ""
            print(f"  style={style!r} text={text(child)!r}")
        elif tag == "tbl":
            for row_index, row in enumerate(child.findall("w:tr", NS)):
                cells = []
                for cell in row.findall("w:tc", NS):
                    cells.append(" | ".join(text(p) for p in cell.findall("w:p", NS)))
                print(f"  row {row_index}: {cells!r}")

print("\n=== python-docx formatting ===")
doc = Document(SOURCE)
for i, section in enumerate(doc.sections):
    print(
        f"section {i}: {section.page_width.inches:.2f}x{section.page_height.inches:.2f} in, "
        f"margins L/R/T/B={section.left_margin.inches:.2f}/{section.right_margin.inches:.2f}/"
        f"{section.top_margin.inches:.2f}/{section.bottom_margin.inches:.2f} in, "
        f"header/footer={section.header_distance.inches:.2f}/{section.footer_distance.inches:.2f} in"
    )
for index, paragraph in enumerate(doc.paragraphs):
    text_value = paragraph.text
    if not text_value.strip():
        continue
    fmt = paragraph.paragraph_format
    runs = []
    for run in paragraph.runs:
        runs.append({
            "text": run.text,
            "font": run.font.name,
            "size": round(run.font.size.pt, 1) if run.font.size else None,
            "bold": run.bold,
            "italic": run.italic,
            "underline": run.underline,
            "caps": run.font.all_caps,
        })
    print({
        "p": index,
        "text": text_value,
        "alignment": str(paragraph.alignment),
        "before": round(fmt.space_before.pt, 1) if fmt.space_before else None,
        "after": round(fmt.space_after.pt, 1) if fmt.space_after else None,
        "line": fmt.line_spacing,
        "first": round(fmt.first_line_indent.inches, 2) if fmt.first_line_indent else None,
        "left": round(fmt.left_indent.inches, 2) if fmt.left_indent else None,
        "page_break_before": fmt.page_break_before,
        "keep_with_next": fmt.keep_with_next,
        "runs": runs,
    })
