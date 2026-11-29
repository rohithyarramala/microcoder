"""Rough self-similarity check (Turnitin-style word 8-gram overlap) of a PDF against earlier public texts.

python scripts/similarity_check.py paper/conf/main.pdf paper/access/main.pdf paper/esl/main.pdf
Reports, for the first PDF, the share of its words covered by 8-grams that also occur in each other PDF
(references section excluded), and lists the longest overlapping passages.
"""
import re, subprocess, sys

def words(pdf):
    t = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True).stdout
    t = re.split(r"\n\s*R\s?EFERENCES\s*\n", t, flags=re.I)[0]
    t = re.sub(r"-\n\s*", "", t)
    return re.findall(r"[a-z0-9]+", t.lower())

def coverage(a, b, n=8):
    grams = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    cov = [False] * len(a)
    for i in range(len(a) - n + 1):
        if tuple(a[i:i + n]) in grams:
            for j in range(i, i + n): cov[j] = True
    return cov

a = words(sys.argv[1]); total = [False] * len(a)
for other in sys.argv[2:]:
    c = coverage(a, words(other)); total = [x or y for x, y in zip(total, c)]
    print(f"vs {other}: {100 * sum(c) / len(a):.1f}% of {len(a)} words")
print(f"combined: {100 * sum(total) / len(a):.1f}%")
runs, i = [], 0
while i < len(a):
    if total[i]:
        j = i
        while j < len(a) and total[j]: j += 1
        runs.append((j - i, " ".join(a[i:j]))); i = j
    else: i += 1
for n, s in sorted(runs, reverse=True)[:12]: print(f"[{n}] {s[:160]}")
