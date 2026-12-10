# Part4_docs

Reports and poster of Team Group6.

| File | Status |
|---|---|
| `ECE284_Team_Group6_FPGA_Report.pdf` | Done. Project Part 1, Step 5: FPGA mapping of the vanilla `corelet` (2 pages) |
| `ECE284_Team_Group6_Poster.pdf` | Done. Poster as presented |
| `ECE284_Team_Group6_Progress_Report.pdf` | Done. Progress report as submitted |
| `ECE284_Team_Group6_Report.pdf` | Not here yet. The draft is `src/report/report.pdf` |

## Final report draft

`src/report/` holds the LaTeX source of the final report in the ACL template (6 pages maximum).

- Written: Section 5 (FPGA Mapping) and Section 7.1 (Alpha 1: Pipelining). Together they take less than one page.
- Every other section is a heading with a red "To be written." marker (`\pending` in `report.tex`). Remove each marker when the section is filled in.
- Section 8 is for work added after the poster session, which the course asks to be named explicitly.

Build, from `src/report/`:

```
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

When the report is complete, copy `report.pdf` to `Part4_docs/ECE284_Team_Group6_Report.pdf`.

## FPGA report

Source: `src/fpga_report/fpga_report.tex` (build with `pdflatex fpga_report` twice). Every number comes from the Quartus reports in `Part1_Vanilla/hardware/quartus/output_files/`.

| Parameter | Value |
|---|---|
| Fmax | 127.57 MHz |
| Switching activity | 20% |
| PVT corner | ss, 1.2 V, 100 C |
| Thermal dynamic power | 298.93 mW |
| Total logic elements | 17,325 |
| Total registers | 12,099 |
| Total operations | 8 x 8 x 2 = 128 |
| GOPs/s | 16.33 |
| TOPs/W | 0.0546 |
