#!/usr/bin/env python3
"""Fill report.md.in with numbers.json, write the Markdown report, and print it to PDF.
usage: render.py REPORT_DIR CHROMIUM"""
import html, json, re, subprocess, sys, tempfile
from pathlib import Path

root, chrome = Path(sys.argv[1]).resolve(), sys.argv[2]
V = json.load(open(root / "build/numbers.json"))["V"]
md = re.sub(r"\{\{(\w+)\}\}", lambda m: str(V[m[1]]).strip("\n"), (root / "build/report.md.in").read_text())
NAME = "Bismuth-Research-Report"
(root / f"{NAME}.md").write_text(md)

SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ᵖ", "0123456789−+p")); SUB = dict(zip("₀₁₂₃₄₅₆₇₈₉ₑₒ", "0123456789eo"))
def scripts(t):
    t = re.sub("[" + "".join(SUP) + "]+", lambda m: "<sup>" + "".join(SUP[c] for c in m[0]) + "</sup>", t)
    return re.sub("[" + "".join(SUB) + "]+", lambda m: "<sub>" + "".join(SUB[c] for c in m[0]) + "</sub>", t)

def inline(t):
    t = html.escape(t, quote=False); codes = []
    t = re.sub(r"`([^`]+)`", lambda m: codes.append(m[1]) or f"\0{len(codes)-1}\0", t)
    t = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = scripts(t).replace("N_v", "<i>N</i><sub>v</sub>").replace("c_sw", "<i>c</i><sub>sw</sub>")
    return re.sub("\0(\\d+)\0", lambda m: f"<code>{codes[int(m[1])]}</code>", t)

def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    align = ["right" if a.endswith(":") and not a.startswith(":") else "center" if a.startswith(":") and a.endswith(":") else "left" for a in cells[1]]
    def row(r, tag):
        return "<tr>" + "".join(f'<{tag} class="{a}">{inline(c)}</{tag}>' for c, a in zip(r, align)) + "</tr>"
    cls = "long" if len(cells) > 11 else "short" if len(cells) <= 8 else ""
    if cells[0][0] == "" or len(cells[0]) >= 8: cls += " wide" if len(cells[0]) >= 7 else ""
    body = []
    for i, r in enumerate(cells[2:]):
        t = row(r, "td")
        if i and r[0].startswith("0x") and r[0] != cells[2:][i - 1][0]: t = t.replace("<tr>", '<tr class="group">')
        body.append(t)
    return f'<table class="{cls.strip()}"><thead>{row(cells[0], "th")}</thead><tbody>{"".join(body)}</tbody></table>'

out, L, i = [], md.split("\n"), 0
special = re.compile(r"(#|\||- |\d+\. |!\[|    |$)")
while i < len(L):
    l = L[i]
    if not l.strip(): i += 1
    elif m := re.match(r"(#+) (.*)", l):
        n = len(m[1]); out.append(f"<h{n}>{inline(m[2])}</h{n}>"); i += 1
    elif l.startswith("|"):
        j = i
        while j < len(L) and L[j].startswith("|"): j += 1
        t = table(L[i:j]); i = j
        if out and out[-1].startswith("<p><strong>Table"):
            t = f'<figure class="tab{" keep" if "long" not in t[:40] else ""}"><figcaption>{out.pop()[3:-4]}</figcaption>{t}</figure>'
        out.append(t)
    elif m := re.match(r"!\[(.*)\]\((.*)\)", l):
        cap = re.sub(r"^(Figure \d+\.)", r"<strong>\1</strong>", inline(m[1]))
        out.append(f'<figure class="fig"><img src="{m[2].replace(".png", ".svg")}" alt=""><figcaption>{cap}</figcaption></figure>'); i += 1
    elif l.startswith("    "):
        j = i
        while j < len(L) and L[j].startswith("    "): j += 1
        out.append('<div class="eq">' + "<br>".join(inline(x[4:]).replace("      ", "&emsp;&emsp;") for x in L[i:j]) + "</div>"); i = j
    elif re.match(r"- |\d+\. ", l):
        tag = "ul" if l.startswith("- ") else "ol"; items = []
        while i < len(L) and re.match(r"- |\d+\. ", L[i]):
            items.append(inline(re.sub(r"^(- |\d+\. )", "", L[i]))); i += 1
        out.append(f"<{tag}>" + "".join(f"<li>{x}</li>" for x in items) + f"</{tag}>")
    else:
        j = i + 1
        while j < len(L) and not special.match(L[j]): j += 1
        out.append(f"<p>{inline(' '.join(L[i:j]))}</p>"); i = j

body = "\n".join(out)
body = re.sub(r"(<h2>Summary in plain language</h2>.*?)(?=<h2>)", r'<section class="plain">\1</section>', body, count=1, flags=re.S)
body = re.sub(r"<h2>References</h2>(.*?)(?=<h2>)", r'<section class="refs"><h2>References</h2>\1</section>', body, count=1, flags=re.S)
CSS = """
@page { size: A4; margin: 20mm 19mm 19mm; @bottom-center { content: counter(page); font: 8.5pt 'Liberation Sans'; color: #666; } }
body { font: 10.3pt/1.45 'Liberation Serif', serif; color: #161616; margin: 0; hyphens: manual; }
h1, h2, h3, table, figcaption { font-family: 'Liberation Sans', sans-serif; }
h1 { font-size: 20pt; line-height: 1.2; margin: 0 0 6pt; } h1 + p { font-size: 12pt; margin: 0 0 8pt; } h1 + p strong { font-weight: 400; }
h1 + p + p { font-family: 'Liberation Sans'; font-size: 9pt; color: #555; margin: 0 0 14pt; }
h2 { font-size: 13.5pt; margin: 20pt 0 6pt; } h3 { font-size: 10.8pt; margin: 13pt 0 4pt; }
h2, h3 { break-after: avoid; line-height: 1.25; } p { margin: 0 0 7pt; orphans: 3; widows: 3; } li { margin: 0 0 3.5pt; } ul, ol { margin: 0 0 8pt; padding-left: 17pt; }
p:has(+ ul), p:has(+ ol), p:has(+ .eq), p:has(+ table) { break-after: avoid; } li { break-inside: avoid; }
a { color: #1d4f91; text-decoration: none; } sup, sub { font-size: .72em; line-height: 0; } code { font: 8.8pt 'DejaVu Sans Mono', monospace; }
.plain { background: #f2f5f9; padding: 10pt 14pt 5pt; margin-bottom: 14pt; } .plain h2 { margin-top: 0; }
.eq { margin: 4pt 0 9pt 22pt; font-size: 11pt; line-height: 1.6; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 8.4pt; line-height: 1.32; margin: 3pt 0 11pt; font-variant-numeric: tabular-nums; border-top: 1pt solid #222; border-bottom: 1pt solid #222; }
th { font-weight: 600; border-bottom: .6pt solid #222; vertical-align: bottom; } th, td { padding: 3pt 7pt 3pt 0; text-align: left; vertical-align: top; }
td { border-bottom: .4pt solid #dcdcdc; } th:last-child, td:last-child { padding-right: 0; } tr { break-inside: avoid; } thead { display: table-header-group; }
th.right, td.right { text-align: right; } th.center, td.center { text-align: center; } tr.group td { border-top: .8pt solid #777; } table.wide { font-size: 7.9pt; } td.right, table.wide td:first-child { white-space: nowrap; } table.short { break-inside: avoid; }
figure { margin: 9pt 0 11pt; } figure.keep, figure.fig { break-inside: avoid; } figcaption { font-size: 8.6pt; line-height: 1.38; color: #333; break-after: avoid; } .tab figcaption strong { font-weight: 400; }
.fig img { width: 100%; display: block; margin-bottom: 4pt; } .refs { font-size: 9.2pt; line-height: 1.38; }
"""
title = re.search(r"^# (.*)", md, re.M)[1]
doc = f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{CSS}</style></head><body>{body}</body></html>'
page = root / "build/report.html"
page.write_text(doc.replace('src="figures/', f'src="../figures/'))
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp}", "--no-pdf-header-footer",
                    f"--print-to-pdf={root / (NAME + '.pdf')}", page.as_uri()], check=True, stderr=subprocess.DEVNULL, timeout=120)
