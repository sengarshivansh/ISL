# paper/ layout

| Folder or file | What it is | Edit? |
|---|---|---|
| `phase1_backup/` | **Phase 1, frozen** (conference version): `paper_phase1_conference.pdf`, `paper_explanation_phase1.pdf`, exact sources. Git tag `phase1-conference`. Primary presentation and fallback. | **Never** |
| `phase2/` | **Phase 2, active** (journal version, target IEEE Access): `paper_phase2_journal.tex/.pdf`, `explanation/EXPLANATION_phase2.md` and `explanation/pdf/paper_explanation_phase2.pdf`. | **Yes, all new work goes here** |
| `main.tex`, `figs/`, `explanation/`, … (top level) | The phase 1 working copy, kept only for history. Same content as `phase1_backup/`. | No |

## Building phase 2

- **Paper:**
  ```
  cd paper/phase2 && tectonic -X compile paper_phase2_journal.tex
  ```
- **Table:**
  ```
  python -m islt.report runs/runs_v2 --out paper/phase2/results_table.tex
  ```
- **Figures:**
  ```
  python -m islt.figures runs/runs_v2 --out paper/phase2/figs
  ```
- **Explanation:** from `paper/phase2/explanation`, run:
  ```
  pandoc EXPLANATION_phase2.md -o pdf/paper_explanation_phase2.pdf --pdf-engine=tectonic -V geometry:margin=2.2cm -V mainfont="Arial" -V monofont="Menlo" -V fontsize=11pt -V colorlinks=true --toc --metadata title="FaST-ISL phase 2 (journal): plain-language explanation"
  ```
