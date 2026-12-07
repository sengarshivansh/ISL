# Phase 1 backup: conference version (frozen 7 Dec 2026)

This is the **primary presentation and backup**. If phase 2 (the journal work) is not finished by the deadline, present this.

## Files

- `paper_phase1_conference.pdf`: the paper (IEEE conference style; authors Dr. Smriti Srivastava, Gauri, Shivansh Shekhar, Surjojoti Som).
- `paper_explanation_phase1.pdf` and `.md`: a plain-language explanation of every decision, with strengths and weaknesses.
- `source/`: the exact LaTeX sources and figures.
  - Rebuild with: `cd source && tectonic -X compile main.tex`.

## Version and results

- Git tag: `phase1-conference`.
- Results (iSign, own video-disjoint split; seed-robust):
  - **2× signing speed:** BLEU-4 2.11 ± 0.09 (final model) vs 1.55 ± 0.02 (baseline); all 12 seed pairs p < 0.001.
  - **Negation recall:** 51–57 % vs 42–47 %.
  - **Live segmentation, boundary F1 without pauses:** 65–74 % vs 32–37 %.
  - **Laptop CPU:** 47 fps; 180–240 ms per sentence.
