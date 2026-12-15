#!/usr/bin/env python3
"""Render docs/module_summary.md to module_summary.pdf (needs: pip install markdown weasyprint)."""
import sys
from pathlib import Path
import markdown
from weasyprint import HTML
root = Path(__file__).resolve().parent.parent if len(sys.argv) < 2 else Path(sys.argv[1])
md = (root / "docs/module_summary.md").read_text()
main, refs = md.split("\n## References\n")
html_main = markdown.markdown(main, extensions=["tables", "fenced_code", "sane_lists"])
html_refs = markdown.markdown(refs, extensions=["sane_lists"])
title_block = ""
css = """
@page { size: Letter; margin: 1in 1in 0.9in 1in; @bottom-center { content: counter(page); font: 10pt 'Liberation Serif'; } @top-right { content: 'BillCheck: Synthesis of an Integrated AI System'; font: 9pt 'Liberation Serif'; color: #555; } }
body { font-family: 'Liberation Serif', 'Times New Roman', serif; font-size: 11pt; line-height: 1.38; color: #111; }
h1 { font-size: 20pt; text-align: center; margin: 0.2in 0 0.15in; }
h2 { font-size: 14.5pt; margin-top: 0.3in; border-bottom: 0.6pt solid #888; padding-bottom: 2pt; page-break-after: avoid; }
h3 { font-size: 12pt; margin-top: 0.2in; page-break-after: avoid; }
p, li { text-align: left; orphans: 3; widows: 3; }
code { font-family: 'Liberation Mono', monospace; font-size: 8.8pt; background: #f3f3f3; padding: 0 2pt; word-break: break-all; }
pre { background: #f3f3f3; padding: 6pt; font-size: 8pt; white-space: pre-wrap; word-break: break-all; }
pre code { background: none; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9pt; line-height: 1.25; }
th, td { border: 0.5pt solid #999; padding: 3pt 4pt; vertical-align: top; text-align: left; word-break: break-word; }
th { background: #e8e8e8; }
tr { page-break-inside: avoid; }
img { max-width: 100%; display: block; margin: 8pt auto; max-height: 5.0in; }
a { color: #0b3d91; text-decoration: none; word-break: break-all; }
.refs p { padding-left: 0.5in; text-indent: -0.5in; margin: 0 0 8pt; text-align: left; }
.refs { page-break-before: always; }
.refs h2 { text-align: center; border: none; }
"""
doc = f"<html><head><meta charset='utf-8'><title>BillCheck: Synthesis of an Integrated AI System for Medical Bill Review</title><style>{css}</style></head><body>{html_main}<div class='refs'><h2>References</h2>{html_refs}</div></body></html>"
out = root / "module_summary.pdf"
HTML(string=doc, base_url=str(root / "docs") + "/").write_pdf(str(out))
print("wrote", out)
