# Plan after the ESL desk reject (29 Nov 2026)

ESL (IEEE-ESL-Nov-26-0994) returned the letter without review: *"lack of sufficient research contributions …
nor any comparison with related work establishing it as a new state of the art."* Two gaps follow from that:

1. **No baselines.** We report our own model only. Nothing shows a simpler or existing method would do worse.
2. **No hardware.** Nothing has run on an ESP32-S3; latency is an estimate. Weak for an embedded venue.

## Target venue

| Option | Deadline | Notes |
|---|---|---|
| **A. IEEE CONECCT 2027** (Bengaluru, 29–31 Jul 2027, IEEE Bangalore Section) | **15 Dec 2026** per the homepage (notification 15 Feb 2027) | Has a VLSI & Embedded Systems focus area. CFP, page limit, fees and Xplore status not yet published: the CFP/registration pages were 404 on 29 Nov. Tight: 16 days. |
| **B. FACT-2027** (Bhopal, 25–26 Jun 2027, IEEE) | not yet published | Lists Embedded AI (TinyML) as a topic. More time for hardware work. |
| C. Other IEEE conferences in Xplore | check monthly | Confirm "IEEE technically co-sponsored" and the Xplore conference record before paying anything. |

Decision rule: go for A only if the ESP32-S3 board is in hand by **~5 Dec**; otherwise B.

## Work items (in order)

### 1. Baselines on the same benchmark (no hardware, ~3–4 days)
- **Retrieval / template matcher**: nearest training instruction (TF-IDF or BM25 over instructions) → copy its
  reference code, rename function/arguments from the request. Zero parameters. This is the comparison a reviewer
  asks first. If it matches our model in-family, say so: it changes the claim, not the honesty.
- **Small pretrained code model, quantised**: e.g. a ~135M–500M code-capable model in INT8/INT4, few-shot prompted,
  same prompts, same unit tests, same SA trick. Gives the "200× bigger model" reference point.
  Needs a model download (~0.3–1 GB) — ask first; disk has ~12 GB free.
- Same harness: `microcoder/evaluate.py` scoring, both splits, mean ± s.d. where it has seeds.
- Run on 10 tasks first, then the full splits (test once, then bulk).

### 2. Real hardware (needs a board, ~2–3 days once it arrives)
- **Buy**: ESP32-S3 dev board with octal PSRAM (an **N8R8** or N16R8 module, e.g. ESP32-S3-DevKitC-1-N8R8 or a
  compatible clone). ~₹600–1,200. Purchase is yours.
- Flash with `esp32/run_lab.sh board`, capture the UART log, score with `scripts/score_device_log.py`
  → `results/device_*board*.json`. `make_tables.py` then fills the measured latency rows automatically
  (`\devdecode`), replacing the estimate. Test one prompt first.
- Optional, strong for embedded venues: **energy per generated function** with a USB power meter
  (~₹500) or an INA219 breakout (~₹200).
- First board run of the MicroPython REF loop (`app/ref.py`) — only claim it if it runs.

### 3. Paper rewrite (~3 days)
- Lead with the comparison table: ours vs retrieval vs pretrained, accuracy × flash × latency × energy.
- Contribution stated as: *smallest code model shown to run on a microcontroller, measured end to end*,
  plus the equal-budget repair-vs-resample result.
- Apply `paper/esl/REVISION_NOTES.md`. All numbers from `paper/generated/`.
- Independent claim audit before submission (as for the ESL letter and preprint v2).
- Conference template and page limit per the CFP once it is published.

## Not doing
- No resubmission to ESL without a substantially new contribution.
- No IEEE Access (APC too costly).

## Submitted (29 Nov 2026)
IEEE SANKALP 2027 (IEEE conference record 73342), Track 8: Electronic Devices, Sensors, and Systems.
CMT paper ID **1903**, submitted 2026-11-29 20:02 IST. File: paper/conf/main.pdf at commit 29f831a.
Notification 11 Jan 2027; camera-ready 15 Feb 2027; registration 15 Feb – 10 Mar 2027 (Indian student
₹6,000 IEEE member / ₹7,000 non-member; virtual presentation offered); conference 9–11 Apr 2027.
Do not submit this work elsewhere while it is under review.
