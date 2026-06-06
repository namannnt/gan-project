"""Convert research_paper.md to research_paper.docx"""
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
import re

doc = Document()

# Page margins
for section in doc.sections:
    section.top_margin    = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin   = Inches(1.25)
    section.right_margin  = Inches(1.25)

# Default font
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(12)

def add_heading(doc, text, level):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = h.runs[0] if h.runs else h.add_run(text)
    run.font.name = 'Times New Roman'
    if level == 0:
        run.font.size = Pt(16)
        run.font.bold = True
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif level == 1:
        run.font.size = Pt(14)
        run.font.bold = True
    elif level == 2:
        run.font.size = Pt(13)
        run.font.bold = True
    else:
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.italic = True
    return h

def add_paragraph(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    # Handle bold (**text**)
    parts = re.split(r'\*\*(.*?)\*\*', text)
    for i, part in enumerate(parts):
        run = p.add_run(part)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        if i % 2 == 1:
            run.bold = True
    return p

def add_code_block(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Courier New'
    run.font.size = Pt(9)
    p.paragraph_format.left_indent = Inches(0.5)
    return p

def add_table_from_md(doc, lines):
    rows = [l for l in lines if l.startswith('|') and '---' not in l]
    if not rows:
        return
    data = []
    for row in rows:
        cells = [c.strip() for c in row.strip('|').split('|')]
        data.append(cells)
    if not data:
        return
    ncols = len(data[0])
    table = doc.add_table(rows=len(data), cols=ncols)
    table.style = 'Table Grid'
    for i, row in enumerate(data):
        for j, cell in enumerate(row):
            tc = table.rows[i].cells[j]
            tc.text = cell
            for para in tc.paragraphs:
                for run in para.runs:
                    run.font.name = 'Times New Roman'
                    run.font.size = Pt(10)
                    if i == 0:
                        run.bold = True
    doc.add_paragraph()

# Read markdown
with open('research_paper.md', 'r', encoding='utf-8') as f:
    content = f.read()

lines = content.split('\n')
i = 0
table_buffer = []
in_table = False
in_code = False
code_buffer = []

while i < len(lines):
    line = lines[i]

    # Code block
    if line.strip().startswith('```'):
        if not in_code:
            in_code = True
            code_buffer = []
        else:
            in_code = False
            add_code_block(doc, '\n'.join(code_buffer))
        i += 1
        continue

    if in_code:
        code_buffer.append(line)
        i += 1
        continue

    # Table
    if line.startswith('|'):
        table_buffer.append(line)
        i += 1
        continue
    else:
        if table_buffer:
            add_table_from_md(doc, table_buffer)
            table_buffer = []

    # Headings
    if line.startswith('# ') and not line.startswith('## '):
        add_heading(doc, line[2:].strip(), 0)
    elif line.startswith('## '):
        add_heading(doc, line[3:].strip(), 1)
    elif line.startswith('### '):
        add_heading(doc, line[4:].strip(), 2)
    elif line.startswith('#### '):
        add_heading(doc, line[5:].strip(), 3)
    elif line.strip() == '---':
        doc.add_paragraph()
    elif line.strip() == '':
        pass
    else:
        # Strip markdown links and inline code
        clean = re.sub(r'`([^`]+)`', r'\1', line)
        add_paragraph(doc, clean)

    i += 1

# Flush remaining table
if table_buffer:
    add_table_from_md(doc, table_buffer)

doc.save('research_paper.docx')
print("Saved: research_paper.docx")
