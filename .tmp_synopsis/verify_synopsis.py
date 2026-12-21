from pathlib import Path
from zipfile import ZipFile

from docx import Document


OUTPUT = Path(r"C:\Users\vishu\OneDrive\Desktop\Personalized-Career-Mentor-AI-with-Skill-Gap-Analysis\deliverables\Personalized_Career_Mentor_AI_Synopsis.docx")
REQUIRED = [
    "Abstract",
    "Motivation",
    "Introduction",
    "Objectives",
    "Future Scope",
    "Findings",
    "Analysis Phase",
    "Requirement Analysis",
    "Data Flow Diagram (DFD) / Use Case Diagram",
    "System Flow",
    "Technology Stack (Web Development)",
    "System Design & Methodology",
    "Expected Outcomes (Website / Web App)",
    "References",
]
FORBIDDEN = [
    "A short summary (",
    "Explain why your team selected this topic:",
    "Briefly describe the project to be developed:",
    "List of functional and non-functional requirements.",
    "Show data flow or use case of the system.",
    "Any initial workflow or process chart.",
    "Node.js, Express.js (or similar).",
    "MySQL / MongoDB.",
]

with ZipFile(OUTPUT) as package:
    broken_member = package.testzip()
    assert broken_member is None, f"Corrupt DOCX package member: {broken_member}"
    document_xml = package.read("word/document.xml")
    assert b"<w:body" in document_xml and b"<w:sectPr" in document_xml
    assert document_xml.count(b"<w:numPr>") >= 40, "Expected real numbered/bulleted list formatting"

document = Document(OUTPUT)
text = "\n".join(paragraph.text for paragraph in document.paragraphs)
assert len(text) > 8000, "Synopsis content is unexpectedly short"
for section in REQUIRED:
    assert section in text, f"Missing required section: {section}"
for item in FORBIDDEN:
    assert item not in text, f"Template guidance was not replaced: {item}"
for section in document.sections:
    assert round(section.page_width.inches, 2) == 8.27
    assert round(section.page_height.inches, 2) == 11.69
    assert all(round(value.inches, 2) == 1.00 for value in [
        section.top_margin,
        section.bottom_margin,
        section.left_margin,
        section.right_margin,
    ])

print(f"Verified: {OUTPUT.name}")
print(f"Paragraphs: {len(document.paragraphs)}")
print(f"Character count: {len(text)}")
page_breaks = sum(p._p.xpath(".//w:br[@w:type='page']") != [] for p in document.paragraphs)
print(f"Explicit page breaks: {page_breaks}")
