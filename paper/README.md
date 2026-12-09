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


## Phase 2: IEEE Access version (main from 8 Dec 2026)
- Main file: `paper/phase2/paper_phase2_access.tex` → `paper_phase2_access.pdf`. Build: `paper/phase2/build_access.sh` (pdfLaTeX from TinyTeX in `~/Library/TinyTeX`).
- The IEEE Access class and fonts live in `paper/phase2/ieeeaccess/` (local only, not on GitHub: they are IEEE's files). Get them from the IEEE Access LaTeX template zip (ieeeaccess.ieee.org → Submission Guidelines).
- The TikZ pipeline figure clashes with the IEEE Access class, so it is pre-rendered: `tectonic -X compile fig_architecture_standalone.tex && mv fig_architecture_standalone.pdf figs/fig_architecture.pdf`.
- `paper_phase2_journal.tex` (IEEEtran layout) is superseded; edit the Access file from now on.

## Complete project guide (for new teammates)
- `paper/project_guide/FaST-ISL_Complete_Project_Guide.md` → `pdf/FaST-ISL_Complete_Project_Guide.pdf` (24 pages): the whole project explained simply. Update it when results change. Build: `cd paper/project_guide && pandoc FaST-ISL_Complete_Project_Guide.md -o pdf/FaST-ISL_Complete_Project_Guide.pdf --pdf-engine=tectonic -V geometry:margin=2.2cm -V mainfont="Arial" -V monofont="Menlo" -V fontsize=11pt -V colorlinks=true --toc --toc-depth=2 --metadata title="FaST-ISL: The Complete Project Guide"`

- `paper/phase2/explanation/pdf/FaST-ISL_visual_explanation.pdf` (36 slides, 16:9): the phase 2 explanation as a visual, learner-friendly deck. Every short form is expanded in brackets on each slide (the build fails if one is missing). Build: `cd paper/phase2/explanation/slides && python3 build_slides.py` (needs Google Chrome). Update it together with the written explanation when results change.
