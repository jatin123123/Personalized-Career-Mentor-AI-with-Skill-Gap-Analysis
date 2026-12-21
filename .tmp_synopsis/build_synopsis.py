from pathlib import Path
from shutil import copy2

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


WORKSPACE = Path(r"C:\Users\vishu\OneDrive\Desktop\Personalized-Career-Mentor-AI-with-Skill-Gap-Analysis")
TEMPLATE = Path(r"C:\Users\vishu\Downloads\synopsys format.docx")
OUTPUT_DIR = WORKSPACE / "deliverables"
OUTPUT = OUTPUT_DIR / "Personalized_Career_Mentor_AI_Synopsis.docx"

FONT = "Times New Roman"
ARROW_FONT = "MS Gothic"
BLACK = RGBColor(0, 0, 0)
LIST_IDS = {}


def set_run_font(run, size=12, bold=False, italic=False, font_name=FONT):
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:ascii"), font_name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), font_name)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = BLACK


def apply_body_format(paragraph, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    paragraph.alignment = align
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(5)
    fmt.space_after = Pt(5)
    fmt.line_spacing = 1.0
    fmt.keep_together = False
    fmt.widow_control = True


def remove_body_content(document):
    body = document._element.body
    section_properties = body.sectPr
    for child in list(body):
        if child is not section_properties:
            body.remove(child)


def _next_id(elements, attribute):
    values = [int(element.get(qn(attribute))) for element in elements if element.get(qn(attribute), "").isdigit()]
    return max(values, default=0) + 1


def _add_abstract_numbering(numbering, abstract_id, fmt, label, font_name=None):
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    multi = OxmlElement("w:multiLevelType")
    multi.set(qn("w:val"), "singleLevel")
    abstract.append(multi)

    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    level.append(start)
    num_fmt = OxmlElement("w:numFmt")
    num_fmt.set(qn("w:val"), fmt)
    level.append(num_fmt)
    lvl_text = OxmlElement("w:lvlText")
    lvl_text.set(qn("w:val"), label)
    level.append(lvl_text)
    lvl_jc = OxmlElement("w:lvlJc")
    lvl_jc.set(qn("w:val"), "left")
    level.append(lvl_jc)
    paragraph_properties = OxmlElement("w:pPr")
    indent = OxmlElement("w:ind")
    indent.set(qn("w:left"), "720")
    indent.set(qn("w:hanging"), "360")
    paragraph_properties.append(indent)
    level.append(paragraph_properties)
    if font_name:
        run_properties = OxmlElement("w:rPr")
        fonts = OxmlElement("w:rFonts")
        fonts.set(qn("w:ascii"), font_name)
        fonts.set(qn("w:hAnsi"), font_name)
        run_properties.append(fonts)
        level.append(run_properties)
    abstract.append(level)
    numbering.append(abstract)


def _new_number_instance(document, abstract_id):
    numbering = document.part.numbering_part.element
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    num_id = _next_id(numbering.findall("w:num", ns), "w:numId")
    number = OxmlElement("w:num")
    number.set(qn("w:numId"), str(num_id))
    abstract_reference = OxmlElement("w:abstractNumId")
    abstract_reference.set(qn("w:val"), str(abstract_id))
    number.append(abstract_reference)
    numbering.append(number)
    return num_id


def setup_numbering(document):
    numbering = document.part.numbering_part.element
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    abstract_id = _next_id(numbering.findall("w:abstractNum", ns), "w:abstractNumId")
    _add_abstract_numbering(numbering, abstract_id, "bullet", "•", "Symbol")
    decimal_abstract_id = abstract_id + 1
    _add_abstract_numbering(numbering, decimal_abstract_id, "decimal", "%1.")
    LIST_IDS["bullet"] = _new_number_instance(document, abstract_id)
    LIST_IDS["decimal_abstract"] = decimal_abstract_id
    start_numbered_list(document)


def start_numbered_list(document):
    LIST_IDS["number"] = _new_number_instance(document, LIST_IDS["decimal_abstract"])


def apply_numbering(paragraph, num_id):
    paragraph_properties = paragraph._p.get_or_add_pPr()
    num_properties = OxmlElement("w:numPr")
    level = OxmlElement("w:ilvl")
    level.set(qn("w:val"), "0")
    number = OxmlElement("w:numId")
    number.set(qn("w:val"), str(num_id))
    num_properties.append(level)
    num_properties.append(number)
    paragraph_properties.append(num_properties)


def add_text(paragraph, text, size=12, bold=False, italic=False, font_name=FONT):
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic, font_name=font_name)
    return run


def add_cover_line(document, text, size=14, bold=False, before=0, after=0):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.line_spacing = 1.15
    add_text(paragraph, text, size=size, bold=bold)
    return paragraph


def add_section_heading(document, title, page_break=False):
    paragraph = document.add_paragraph()
    if page_break:
        paragraph.paragraph_format.page_break_before = True
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(5)
    paragraph.paragraph_format.line_spacing = 1.0
    add_text(paragraph, "➤", size=13.5, bold=True, font_name=ARROW_FONT)
    add_text(paragraph, f" {title}", size=13.5, bold=True)
    return paragraph


def add_body(document, text, italic=False):
    paragraph = document.add_paragraph()
    apply_body_format(paragraph)
    add_text(paragraph, text, size=12, italic=italic)
    return paragraph


def add_labeled_body(document, label, text):
    paragraph = document.add_paragraph()
    apply_body_format(paragraph)
    add_text(paragraph, label, size=12, bold=True)
    add_text(paragraph, text, size=12)
    return paragraph


def add_bullet(document, text):
    paragraph = document.add_paragraph()
    apply_body_format(paragraph, WD_ALIGN_PARAGRAPH.LEFT)
    paragraph.paragraph_format.left_indent = Inches(0.35)
    paragraph.paragraph_format.first_line_indent = Inches(-0.18)
    apply_numbering(paragraph, LIST_IDS["bullet"])
    add_text(paragraph, text, size=12)
    return paragraph


def add_numbered(document, text):
    paragraph = document.add_paragraph()
    apply_body_format(paragraph, WD_ALIGN_PARAGRAPH.LEFT)
    paragraph.paragraph_format.left_indent = Inches(0.38)
    paragraph.paragraph_format.first_line_indent = Inches(-0.2)
    apply_numbering(paragraph, LIST_IDS["number"])
    add_text(paragraph, text, size=12)
    return paragraph


def add_subheading(document, title):
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(7)
    paragraph.paragraph_format.space_after = Pt(3)
    paragraph.paragraph_format.keep_with_next = True
    add_text(paragraph, title, size=12, bold=True)
    return paragraph


def shade_paragraph(paragraph, fill="F2F2F2"):
    p_pr = paragraph._p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    p_pr.append(shading)


def add_diagram(document, lines):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.0
    shade_paragraph(paragraph)
    for index, line in enumerate(lines):
        add_text(paragraph, line, size=9.5, font_name="Consolas")
        if index != len(lines) - 1:
            paragraph.add_run().add_break()
    return paragraph


def add_page_break(document):
    document.add_page_break()


def add_contents_item(document, title):
    paragraph = document.add_paragraph()
    apply_body_format(paragraph, WD_ALIGN_PARAGRAPH.LEFT)
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(2)
    add_text(paragraph, title, size=12)
    return paragraph


def build():
    OUTPUT_DIR.mkdir(exist_ok=True)
    copy2(TEMPLATE, OUTPUT)
    doc = Document(OUTPUT)
    remove_body_content(doc)

    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    normal.font.size = Pt(12)
    setup_numbering(doc)

    # Cover page - follows the supplied A4, Times New Roman cover structure.
    add_cover_line(
        doc,
        "PERSONALIZED CAREER MENTOR AI WITH SKILL-GAP ANALYSIS",
        size=24,
        bold=True,
        after=18,
    )
    add_cover_line(doc, "A SYNOPSIS REPORT OF PROJECT", size=14, bold=True, after=14)
    add_cover_line(doc, "Personalized Career Mentor AI with Skill-Gap Analysis", size=14, after=8)
    add_cover_line(doc, "For the course FRONT END WEB DEVELOPMENT (26CA205PCB)", size=14, bold=True, after=8)
    add_cover_line(doc, "In partial fulfillment of requirements for the degree of", size=14, after=4)
    add_cover_line(doc, "MASTER OF COMPUTER APPLICATIONS (MCA)", size=16, bold=True, after=22)
    add_cover_line(doc, "SUBMITTED BY:", size=14, bold=True, after=3)
    add_cover_line(doc, "Name: ____________________________    Roll No.: __________________", size=14, after=10)
    add_cover_line(doc, "August 2026", size=14, after=64)
    add_cover_line(doc, "SUBMITTED TO: ____________________________", size=14, bold=True, after=12)
    add_cover_line(doc, "MASTER OF COMPUTER APPLICATIONS (MCA)", size=16, bold=True, after=8)
    add_cover_line(doc, "Department of Computer Applications", size=14, after=4)
    add_cover_line(doc, "Krishna Institute of Engineering & Technology (KIET)", size=14, after=4)
    add_cover_line(doc, "Ghaziabad, Delhi-NCR, Uttar Pradesh, India", size=14, after=0)

    # Contents page.
    add_page_break(doc)
    add_section_heading(doc, "Contents")
    for item in [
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
    ]:
        add_contents_item(doc, item)

    # Abstract and motivation.
    add_page_break(doc)
    add_section_heading(doc, "Abstract")
    add_body(
        doc,
        "Recruiters and job seekers commonly compare a resume with a job description manually. "
        "This process is slow, inconsistent, and often fails to identify the specific skills that influence "
        "shortlisting. Personalized Career Mentor AI with Skill-Gap Analysis is a web application that compares "
        "candidate resume content with a target job description and returns a structured, role-specific assessment. "
        "The application accepts pasted resume and job-description text, supports PDF resume text extraction, and "
        "uses a Groq-hosted large language model through LangChain to generate JSON results. The results include "
        "matched skills, missing skills, transferable skills, experience and education observations, a match percentage, "
        "selection probability, improvement areas, recommendations, and interview-preparation prompts."
    )
    add_body(
        doc,
        "The user interface is built with Next.js and React and presents the analysis through an interactive dashboard. "
        "A Chrome Extension complements the website by detecting LinkedIn job pages and extracting the visible job "
        "information for analysis. The backend is implemented with FastAPI and validates the model response against "
        "a Pydantic schema before returning it to the client. The project demonstrates how a modern web interface, "
        "a lightweight API, document parsing, and generative AI can be combined to support informed, personalised "
        "career preparation."
    )

    add_section_heading(doc, "Motivation")
    add_body(
        doc,
        "Applicants frequently receive only a generic rejection or no feedback after submitting a resume. At the same "
        "time, a single candidate may apply to positions with different technical, domain, and experience requirements. "
        "The project was selected to make job-specific feedback more accessible: instead of providing a universal "
        "resume score, it evaluates the candidate against the requirements of one selected role."
    )
    add_bullet(doc, "It addresses a real-world employment workflow in which candidates must quickly adapt their resumes to different job descriptions.")
    add_bullet(doc, "It helps users identify concrete skill gaps, relevant strengths, and interview topics before applying or preparing for a role.")
    add_bullet(doc, "It applies emerging web and AI technologies, including React, FastAPI, LangChain, Groq-hosted language models, structured JSON output, and a Manifest V3 browser extension.")

    # Introduction, objectives, scope, and findings.
    add_page_break(doc)
    add_section_heading(doc, "Introduction")
    add_labeled_body(doc, "Domain: ", "Career guidance, recruitment technology, resume screening, and AI-assisted web applications.")
    add_labeled_body(
        doc,
        "Problem addressed: ",
        "Manual resume-to-job matching requires time and may miss important keywords or qualifications. Applicants need clear, role-relevant feedback that distinguishes skills already demonstrated from requirements that need attention."
    )
    add_labeled_body(
        doc,
        "Proposed solution: ",
        "A browser-based career mentor that accepts a resume and target job description, extracts text from an uploaded PDF when needed, requests a structured AI analysis, and displays the result as an actionable skill-gap report."
    )
    add_labeled_body(
        doc,
        "Core technologies: ",
        "Next.js, React, JavaScript, CSS3, FastAPI, Python, Pydantic, LangChain, langchain-groq, Groq-hosted Llama models, pypdf, and a Chrome Manifest V3 extension."
    )

    add_section_heading(doc, "Objectives")
    start_numbered_list(doc)
    for objective in [
        "Provide a responsive interface for entering a job description and resume text, with optional PDF resume upload.",
        "Compare both inputs using a structured AI prompt that keeps recommendations relevant to the target role.",
        "Return validated analysis fields for matched, missing, and additional skills; experience and education alignment; match percentage; strengths; improvement areas; recommendations; and interview questions.",
        "Visualise the results in a clear dashboard so users can interpret the match score and prioritise improvements.",
        "Reduce manual copying of LinkedIn job descriptions through a Chrome extension that detects job pages and extracts title, company, and description text.",
    ]:
        add_numbered(doc, objective)

    add_section_heading(doc, "Future Scope")
    for scope in [
        "Add secure user accounts and a database so users can keep multiple resume versions, saved analyses, and progress history.",
        "Support DOCX resumes, optical character recognition for scanned PDFs, and editable job-description templates.",
        "Add explainable scoring, keyword evidence, and a comparison view across several job postings.",
        "Introduce resume rewriting suggestions, learning-roadmap integration, and analytics that track skill-gap closure over time.",
        "Harden the LinkedIn extraction module against page-layout changes and expand the extension to supported job portals with permission-aware integrations.",
    ]:
        add_bullet(doc, scope)

    add_section_heading(doc, "Findings")
    add_body(
        doc,
        "The implemented project is a full-stack, request-based analysis application. The frontend sends the supplied "
        "resume and job-description text to a FastAPI endpoint; the backend composes a role-constrained prompt, invokes "
        "a Groq model through LangChain, parses the response, and returns structured JSON. The dashboard then renders "
        "the output as match metrics, skills groups, recommendations, and interview-preparation content."
    )
    for finding in [
        "The analysis schema explicitly separates matched skills, missing skills, additional skills, strengths, improvement areas, and recommendations, which makes the output easier to consume in the UI.",
        "The PDF route extracts readable text with pypdf before analysis; it does not claim support for image-only or scanned PDFs without selectable text.",
        "The Chrome extension uses Chrome local storage for the extracted resume text and can read LinkedIn job-page content, but the current source does not include a persistent application database or user authentication.",
        "Output quality depends on the completeness of the resume and job description and on the generative model response; LLM output should be treated as career guidance rather than a guaranteed recruitment decision.",
    ]:
        add_bullet(doc, finding)

    # Analysis and requirements.
    add_page_break(doc)
    add_section_heading(doc, "Analysis Phase")
    add_subheading(doc, "Requirement Analysis")
    add_labeled_body(doc, "Primary users: ", "Job seekers using the web application and Chrome users analysing an active LinkedIn job posting.")
    add_subheading(doc, "Functional Requirements")
    for requirement in [
        "Accept a job description and resume text from the web interface.",
        "Accept a PDF resume and extract plain text through the upload-resume API endpoint.",
        "Allow selection of model, analysis depth, and temperature settings from the interface.",
        "Send an analysis request to the backend and return a structured response or an actionable error message.",
        "Display matched skills, missing skills, extra skills, match score, assessments, strengths, improvement areas, recommendations, and interview-preparation prompts.",
        "Let the Chrome extension detect a LinkedIn job page, extract visible job data, save extracted resume text locally, and request analysis from the configured API endpoint.",
        "Provide a downloadable Chrome extension ZIP through the backend endpoint.",
    ]:
        add_bullet(doc, requirement)
    add_subheading(doc, "Non-Functional Requirements")
    for requirement in [
        "Usability: the dashboard must present information clearly on desktop and mobile screen sizes.",
        "Performance: the application should provide loading and error feedback while the AI response is pending.",
        "Reliability: model output is parsed against a Pydantic schema and a JSON fallback is used if required.",
        "Security and configuration: the Groq API key is obtained from environment variables rather than being embedded in the frontend source; CORS is configured for the web frontend and Chrome extension origins.",
        "Compatibility: the extension follows Chrome Manifest V3 and is designed for LinkedIn job URLs.",
        "Maintainability: frontend components, backend routes, service logic, schemas, and utility functions are separated into focused modules.",
    ]:
        add_bullet(doc, requirement)

    # DFD and flow.
    add_page_break(doc)
    add_section_heading(doc, "Data Flow Diagram (DFD) / Use Case Diagram")
    add_body(
        doc,
        "The following Level-0 data flow represents the web application. The browser extension follows the same analysis "
        "path after it extracts a LinkedIn job description."
    )
    add_diagram(doc, [
        "[Candidate]",
        "    |  resume text or PDF + job description",
        "    v",
        "[Next.js / React Web Interface] ---- optional PDF ----> [FastAPI PDF Parser]",
        "    |                                                   |",
        "    |---------------------- analysed text ------------|",
        "    v",
        "[FastAPI /api/analyze] -> [LangChain Prompt + Groq LLM] -> [Pydantic JSON Validation]",
        "    |",
        "    v",
        "[Skills, Match Score, Recommendations, Interview Prompts] -> [Results Dashboard]",
    ])
    add_subheading(doc, "Use Cases")
    for use_case in [
        "Candidate enters or uploads resume information and supplies a target job description.",
        "Candidate chooses the analysis model, depth, and temperature, then requests an analysis.",
        "System extracts text from a PDF when a valid PDF is uploaded.",
        "System analyses resume-job alignment and returns a structured report.",
        "Candidate reviews dashboard insights and may export the returned analysis as JSON.",
        "Chrome extension user opens a LinkedIn job, lets the extension detect and extract job details, and initiates the same analysis flow.",
    ]:
        add_bullet(doc, use_case)

    add_section_heading(doc, "System Flow")
    start_numbered_list(doc)
    for step in [
        "The user opens the website or the Chrome extension on a LinkedIn job page.",
        "The user provides resume text directly, uploads a text-based PDF for extraction, or uses the resume text stored by the extension; the user supplies or extracts the job description.",
        "The user optionally selects the Groq model, analysis depth, and temperature and submits the request.",
        "The client sends JSON to the FastAPI analysis endpoint. For a PDF, the client first calls the PDF upload endpoint to receive extracted text.",
        "The backend constructs a constrained prompt, calls the configured Groq-hosted model through LangChain, parses the response, and validates the required JSON fields.",
        "The backend returns a success response with the analysis object, or a failure response with an error message.",
        "The web dashboard or extension displays the skill-gap report, including score, skill groups, assessments, recommendations, and interview prompts.",
    ]:
        add_numbered(doc, step)

    # Technology and methodology.
    add_page_break(doc)
    add_section_heading(doc, "Technology Stack (Web Development)")
    add_labeled_body(doc, "Frontend: ", "Next.js 16, React 18, JavaScript (JSX), HTML5, CSS3, Framer Motion, Recharts, Lucide React, and canvas-confetti.")
    add_labeled_body(doc, "Backend: ", "Python, FastAPI, Uvicorn, Pydantic, python-dotenv, python-multipart, LangChain, langchain-core, langchain-groq, and pypdf.")
    add_labeled_body(doc, "AI service: ", "Groq API using selectable hosted models; the backend default is llama-3.3-70b-versatile and the response is constrained to the AnalysisResult JSON schema.")
    add_labeled_body(doc, "Browser extension: ", "Chrome Manifest V3, JavaScript, HTML, CSS, Chrome storage, tabs, scripting, activeTab, and content scripts for LinkedIn job pages.")
    add_labeled_body(doc, "Database: ", "No persistent database is included in the current project source. The extension stores extracted resume text locally in Chrome storage; web analysis requests are processed by the API.")
    add_labeled_body(doc, "Tools: ", "Git/GitHub, npm, pip, Visual Studio Code, browser developer tools, and Postman or an equivalent API client for endpoint testing.")
    add_labeled_body(doc, "Deployment configuration: ", "The frontend includes Vercel configuration, while the backend contains Docker and Azure App Service-oriented startup configuration. Environment variables are used for the API URL and Groq key.")

    add_section_heading(doc, "System Design & Methodology")
    add_body(
        doc,
        "The project follows a component-based, client-server design and an iterative development methodology. The frontend "
        "keeps view state for home, input, loading, and results screens, while reusable components isolate input handling, "
        "metrics, charts, skill chips, panels, and extension guidance. The FastAPI service separates request schemas, routes, "
        "PDF extraction, and language-model orchestration so each module has a focused responsibility."
    )
    start_numbered_list(doc)
    for method_step in [
        "Requirement analysis: define the career-analysis workflow, result fields, browser-extension use case, and API contracts.",
        "UI/UX design: design a responsive landing page, input experience, loading state, dashboard, and error feedback.",
        "Frontend development: implement React components and connect the analysis form to the backend API.",
        "Backend API development: implement analysis, PDF upload, health, and extension-download endpoints using FastAPI.",
        "AI integration: create a role-relevant prompt, invoke the Groq model through LangChain, parse JSON, and validate it with Pydantic.",
        "Extension integration: create a Manifest V3 extension that extracts LinkedIn job details and reuses the analysis API.",
        "Testing and deployment: test normal and failure paths manually, build the frontend, configure deployment variables, and deploy the client and API independently.",
    ]:
        add_numbered(doc, method_step)

    # Outcomes and references.
    add_page_break(doc)
    add_section_heading(doc, "Expected Outcomes (Website / Web App)")
    for outcome in [
        "A responsive career-mentor web application that lets a candidate compare a resume with a specific job description.",
        "Optional text extraction from a valid, text-based PDF resume before analysis.",
        "A structured AI-generated report that distinguishes matched, missing, and complementary skills and supplies role-specific recommendations and interview prompts.",
        "A dashboard that communicates the result through score cards, a gauge, skills groups, executive assessment fields, and prioritised actions.",
        "A Chrome extension that reduces manual copy-paste work by reading job details from supported LinkedIn job pages and using locally stored resume text.",
        "A modular codebase that can be extended with authentication, persistence, analytics, additional document formats, and improved evaluation methods.",
    ]:
        add_bullet(doc, outcome)

    add_section_heading(doc, "References")
    start_numbered_list(doc)
    references = [
        "Project source code: frontend/, backend/, and extension/ directories of the Personalized Career Mentor AI project.",
        "Next.js Documentation. https://nextjs.org/docs",
        "React Documentation. https://react.dev/learn",
        "FastAPI Documentation. https://fastapi.tiangolo.com/",
        "Pydantic Documentation. https://docs.pydantic.dev/",
        "LangChain Documentation. https://python.langchain.com/docs/",
        "Groq Documentation. https://console.groq.com/docs/overview",
        "pypdf Documentation. https://pypdf.readthedocs.io/",
        "Chrome Extensions Documentation - Manifest V3. https://developer.chrome.com/docs/extensions/develop/migrate/what-is-mv3",
        "Vercel Documentation. https://vercel.com/docs",
    ]
    for reference in references:
        add_numbered(doc, reference)

    # Keep the template's A4 page system explicit and retain its unadorned header/footer treatment.
    for section in doc.sections:
        section.page_width = Inches(8.27)
        section.page_height = Inches(11.69)
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
        section.header_distance = Inches(0.49)
        section.footer_distance = Inches(0.49)

    doc.core_properties.title = "Personalized Career Mentor AI with Skill-Gap Analysis - Project Synopsis"
    doc.core_properties.subject = "MCA Project Synopsis"
    doc.core_properties.author = ""
    doc.core_properties.comments = "Prepared from the supplied synopsis template and project source code."
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
