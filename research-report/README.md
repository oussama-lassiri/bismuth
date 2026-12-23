# Bismuth research report

- `Bismuth-Research-Report.pdf`: the document to read or send. Revised 20 December 2026, corrected 23 December, 22 pages.
- `Bismuth-Research-Report.md`: the same text in Markdown, with figures from `figures/`.
- `archive-20261218/`: the version of 18 December 2026, unchanged, with its source, numbers and figures.
- `build/report.md.in`: the text. `{{names}}` are filled from `build/numbers.json`.

The results it reports are recorded in
[`comparisons/em1/final-20261220`](../comparisons/em1/final-20261220/README.md).

## Where the numbers come from

- **20 December entries.** `build/extract278.py REPLAY.txt JOB.log build/numbers.json` reads two files that are
  in this repository:
  `comparisons/em1/final-20261220/results-final-20261220/gpu/replay.txt` (the final GPU race) and
  `comparisons/em1/final-20261220/results-enginelab-20261220/evidence/lab-23720926.log` (the solver test).
  Rerun on those copies on 20 December 2026, it left `numbers.json` unchanged.
- **Combined-step entries.** `build/extract_combo.py JOB.log build/numbers.json` reads
  `comparisons/em1/final-20261220/results-combolab-20261220/evidence/lab-23722526.log` and writes only the
  `combo_*` entries and Table 13. It checks that every other entry is left as it was.
- **18 December entries.** `build/extract.py` produced them from the raw cluster archives of GPU273, GPU274,
  Charm16 and GPU276. Those archives are not in the repository, so this step cannot be rerun from a clone.
- **Entered by hand.** The CPU race table (Table 9) and the QUDA-LapH table (Table 14), from
  `comparisons/em1/final-20261220/results-final-20261220/RESULTS.md`.
- **Figures.** `build/figures.py "$PWD"` redraws them from `numbers.json` (needs matplotlib). A redraw gives the
  same drawing; the files differ in a timestamp and in generated ids.

## Rebuilding the PDF

    build/preview.sh "$PWD" /tmp/report-pages

The second folder is wiped first and receives page images for checking. `preview.sh` names a headless Chrome at
a path on the author's workstation: change its `S=` line to your own. It also needs `pdfinfo`, `pdftoppm` and
Python with Pillow.

## Before quoting the report

It is not peer reviewed. Appendix A lists what may and may not be claimed from it. The gauge fields are generated
by us at published parameters, not the research group's, and the rival programs ran with settings we chose.
