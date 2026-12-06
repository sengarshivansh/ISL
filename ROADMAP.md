# ISL Project Roadmap

**Goal:** continuous Indian Sign Language (ISL) from a camera → English text → speech, plus a research paper and a demo website.

**Working title:** *FaST-ISL: Face-aware, Speed-robust, Streaming Translation of Continuous Indian Sign Language*

Every step below ends with a git commit. If a step turns out wrong, `git log` shows the commit just before it, and `git revert <hash>` (or `git checkout <hash> -- <path>`) undoes only that step.

---

## Research gap (checked 21 Nov 2026)

Full analysis: `RESEARCH_GAP_ANALYSIS.md`. The latest check covered all 24 papers in the WSLP 2026 proceedings (aclanthology.org/volumes/2026.wslp-1).

| What current ISL translation systems do | What is missing |
|---|---|
| Use **body and hand keypoints only**: ISLiM (iSign BLEU-4 5.85), Shared-Encoder Contrastive Grounding, Dhamecha et al., SignFlow | **The face.** ISL marks questions, negation and emphasis with the face and head. No WSLP 2026 ISL paper uses face features. |
| Train and test at one natural signing speed | **Robustness to fast signing.** No ISL paper measures what happens when a person signs faster than the training data. |
| Translate pre-cut clips offline (ISLiM: 384 ms per clip) | **Streaming.** No continuous ISL→English system cuts a live, unsegmented stream into sentences and translates as you sign. |

**Our three contributions**

1. **Face-aware fusion.** A gated face stream (mouth, eyes, eyebrows, head pose) added to the body and hand streams, plus an ablation of which facial region matters most for ISL.
2. **Speed robustness.**
   - Training: random temporal resampling at 0.5×–2× speed, plus a speed-normalising motion input.
   - Testing: the iSign test set replayed at 1.5× and 2× speed.
   - The target is a +2 % relative or larger improvement over the body + hands baseline on the normal test set, with a much smaller drop on fast signing.
3. **Streaming system.** Motion-energy pause detection splits a live keypoint stream into sentences, and each sentence is translated as soon as it ends.
   - Output is English text plus speech.
   - We report latency and FPS on a laptop.

---

## Ordered plan

| # | Step | Output | Needs data? | Status |
|---|---|---|---|---|
| 0 | Gap check against latest literature | `ROADMAP.md`, gap table | No | ✅ done |
| 1 | Shared feature layout + normalisation + face regions | `islt/features.py` | No | ✅ done |
| 2 | Dataset loader (shards → tensors), signer-safe split, speed augmentation | `islt/data.py` | No (tested on synthetic) | ✅ done |
| 3 | Model: multi-stream encoder + gated face fusion + T5 decoder; a lighter from-scratch decoder option | `islt/model.py` | No | ✅ done |
| 4 | Training + evaluation (BLEU-4, chrF, ROUGE-L, speed-perturbed test sets) | `islt/train.py`, `islt/evaluate.py` | Runs on synthetic; real run needs data | ✅ done |
| 5 | Ablation configs (no-face / mouth / eyes / eyebrows / head / all; ± speed aug) | `configs/*.yaml`, `scripts/run_ablations.sh` | Real run needs data | ✅ done |
| 6 | Streaming segmenter + real-time translator + TTS | `islt/stream.py` | No | ✅ done |
| 7 | Demo web app: browser MediaPipe → WebSocket → model → captions + voice | `app/` | No (works with untrained model) | ✅ done |
| 8 | Colab GPU training notebook | `colab/train_fastisl.ipynb` | Needs iSign keypoints on Drive | ✅ done |
| 9 | Paper draft (ACL format): intro, related work, method, experimental setup; result tables left as TODO | `paper/` | No | ✅ done |
| 6b | Learned sentence-boundary detector (fast and no-pause signing) | `islt/boundary.py` | Tested on synthetic; iSign run in Colab | ✅ done |
| 10 | **Real experiments** → fill tables → final paper | results, figures | **Yes** | 🔄 in progress: six models complete; see Kaggle runs below |

### Data access for step 10

The iSign keypoint shards have been converted in Kaggle's `isign-convert` notebook. The
`fastisl-train` notebook uses that output and resumes from the previous version's `runs_v2/` output.
Keep any Hugging Face token in notebook secrets, never in code or this repository.

---

## Experiment matrix (step 10)

| ID | Body | Hands | Face | Speed aug | Purpose |
|---|---|---|---|---|---|
| B0 | ✓ | ✓ | – | – | Baseline (the WSLP-style setup) |
| B1 | ✓ | ✓ | – | ✓ | Effect of speed augmentation alone |
| F-mouth | ✓ | ✓ | mouth | ✓ | Region ablation |
| F-eyes | ✓ | ✓ | eyes | ✓ | Region ablation |
| F-brows | ✓ | ✓ | eyebrows | ✓ | Region ablation |
| F-head | ✓ | ✓ | oval + nose (head pose) | ✓ | Region ablation |
| **FaST** | ✓ | ✓ | all, gated | ✓ | Full model |
| FaST-nogate | ✓ | ✓ | all, concat | ✓ | Is the gate needed? |

Every model is evaluated on the iSign test set at **1.0×, 1.5× and 2.0×** speed, and on the question/negation subset (sentences ending in `?`, or containing *not / no / never / don't*).

---

## Results so far: synthetic sanity check (21 Nov 2026)

These numbers come from a toy sign language (`islt/synthetic.py`). In it, questions are marked only by the eyebrows and negation only by a head shake. They show the code does what it should. **They are not ISL results.**

| Model | BLEU-4 | BLEU-4 @2× speed | Question acc | Negation acc |
|---|---|---|---|---|
| Body + hands (baseline) | 68.5 | 16.1 | 65% | 69% |
| + speed aug, multi-rate | 68.7 | 53.7 | 68% | 69% |
| + gated face/head (no speed aug) | 99.7 | 28.1 | 100% | 100% |
| **FaST-ISL (full)** | **98.6** | **83.3** | **100%** | **100%** |

**Continuous signing.** Test sentences were joined 4 at a time into one stream.

| Pause between sentences | Speed | Boundary F1, pause rule | Boundary F1, learned detector |
|---|---|---|---|
| 0.8 s | 1× | 90 | 100 |
| 0.8 s | 2× | 40 | 100 |
| none | 2× | 40 | 100 |

The pause rule breaks as soon as signing gets faster. The learned detector does not.

## First real iSign run (Kaggle, 27 Nov 2026)

The baseline (`B0_body_hands`) was trained for 30 epochs, about 20 minutes per epoch on a T4.

| | BLEU-4 | chrF | ROUGE-L | BLEU-4 @1.5× |
|---|---|---|---|---|
| B0 v1 (test, video-disjoint split) | 0.84 | 14.8 | 9.6 | 1.00 |

**Diagnosis.** The predictions (`runs/v1_B0_body_hands/predictions_speed1.0.tsv`) show the model guesses the topic, not the content. A textbook clip gets "Page number 76"; a news clip gets generic news. The score at 1.5× speed is no worse than at normal speed, which also shows the model hardly reads the signing.

**v2 fix** (`configs/isign_base.yaml`):
- Word dropout 0.25 on the decoder input.
- Clip↔sentence contrastive loss (weight 0.3; identical sentences count as positives).
- No repeated 3-grams when decoding.
- 20 epochs.

The Kaggle notebook now trains B0 and FaST side by side on the two T4s. Results go to `runs_v2/`.

## v2 results on iSign (Kaggle, 28 Nov 2026)

Both main models trained for 20 epochs in parallel on 2 × T4 (B0 ~7.9 h, FaST ~8.4 h). The session ran 10 h 50 min, and B1_speedaug and FaST_noaug were started and saved as `last.pt`.

| Model | BLEU-4 | chrF | ROUGE-L | BLEU-4 @1.5× | BLEU-4 @2× | Drop at 2× |
|---|---|---|---|---|---|---|
| B0 v1 (old training) | 0.84 | 14.8 | 9.6 | 1.00 | – | – |
| B0 v2 (body + hands) | 1.80 | 16.90 | 13.64 | 1.81 | 1.53 | −15 % |
| **FaST v2** | **2.07** | **17.20** | **14.26** | **2.09** | **1.96** | **−5 %** |

- The v2 fix (word dropout, contrastive loss, no-repeat) more than doubled the baseline: 0.84 → 1.80. Both models now beat the iSign paper baseline of 1.47.
- FaST is +15 % relative BLEU-4 over B0, which clears the ≥2 % target. It also beats B0 on chrF and ROUGE-L.
- Fast signing: FaST loses 5 % at 2× speed and B0 loses 15 %.
- Question and negation accuracy (94–95 % / 86 %) are still near majority-class levels. They are not yet evidence for the face stream.
- **Significance** (paired bootstrap, 1,000 resamples, `python -m islt.significance`):
  - at 1×: BLEU-4 +0.27 (95 % CI 0.11–0.43, p = 0.001); chrF +0.30 (p < 0.001);
  - at 2×: BLEU-4 +0.43 (CI 0.27–0.59); chrF +2.22 (p < 0.001).
- **Recall** of the question and negation forms (better evidence than accuracy):
  - question: 27 % → 35 % (169 refs);
  - negation: 42 % → 55 % (530 refs).
  - Confounded with speed aug until B1 is in.
- Validation BLEU-4 plateaued after ~15 epochs (B0 ≈ 0.87, FaST ≈ 1.13), so 20 epochs is enough.
- Predictions are still mostly topic-level (news-like sentences, dates, "Rs 2,000 crore"). The absolute quality is low, as in all published iSign work.
- **To do before claiming:**
  - a second seed;
  - finish the B1_speedaug and FaST_noaug ablations, which resume from `last.pt`;
  - run the face-region runs.

## v2 ablation: face vs speed (Kaggle run 3, 29 Nov 2026)

| Model | Face | Multi-rate + speed aug | BLEU-4 | chrF | BLEU-4 @2× | Kept at 2× | Question recall | Negation recall |
|---|---|---|---|---|---|---|---|---|
| B0 | – | – | 1.80 | 16.90 | 1.53 | 85 % | 27 % | 42 % |
| B1_speedaug | – | ✓ | 1.91 | 16.95 | 1.66 | 87 % | 27 % | 47 % |
| FaST_noaug | ✓ | multi-rate only | **2.21** | **17.63** | 1.69 | 76 % | 35 % | 55 % |
| **FaST** | ✓ | ✓ | 2.07 | 17.20 | **1.96** | **95 %** | 35 % | 55 % |

Paired bootstrap, 1,000 rounds (`runs/runs_v2/significance_factorial.json`):
- **The face is the main gain.**
  - B1 → FaST: +0.16 BLEU-4 at 1× (p = 0.02) and +0.30 at 2× (p < 0.001).
  - B0 → FaST_noaug: +0.41 at 1× (p < 0.001).
- **Multi-rate + augmentation alone** (B0 → B1): +0.11, not significant (p = 0.11).
- **Augmentation is a trade-off.**
  - It costs 0.14 BLEU-4 at 1× (p = 0.03).
  - It gains 0.27 at 2× (p = 0.001) and 1.75 chrF.
- **Interaction:** the face without augmentation is fragile at 2× (it keeps 76 %). Face plus augmentation keeps 95 %.
- **Question/negation recall gain comes from the face:** B1 matches B0 on questions.
- **After run 3:** continue the gate-vs-concat and facial-region ablations, then train a second seed of B0 and FaST.

## Run 4 results: gate and first facial region (Kaggle Version 4, 29 Nov 2026)

FaST_concat and F_eyebrows finished 20 epochs and were evaluated on the same 5,325 video-disjoint
iSign test clips as the earlier models. F_mouth and F_head have resumable `last.pt` checkpoints but no
`results.json`; F_eyes has not started.

| Model | BLEU-4 | chrF | ROUGE-L | BLEU-4 @2× | Question recall (169) | Negation recall (530) |
|---|---:|---:|---:|---:|---:|---:|
| B1_speedaug (no face) | 1.91 | 16.95 | 13.54 | 1.66 | 27 % | 47 % |
| F_eyebrows | **2.44** | **18.13** | **15.68** | **2.17** | 32 % | 51 % |
| FaST_concat (all face, no gate) | 1.64 | 16.39 | 12.84 | 1.70 | 26 % | 47 % |
| FaST (all face, gated) | 2.07 | 17.20 | 14.26 | 1.96 | 35 % | 55 % |

Paired bootstrap on matched predictions, 1,000 rounds and 5,325 shared test clips:

- **Eyebrows vs no face:** F_eyebrows beats B1 by +0.54 BLEU-4 at 1× (95 % CI 0.37–0.72,
  p < 0.001) and +0.51 at 2× (0.33–0.68, p < 0.001).
- **Eyebrows vs all-face FaST:** F_eyebrows is +0.38 BLEU-4 at 1× (0.22–0.53, p < 0.001)
  and +0.20 at 2× (0.04–0.37, p = 0.007). This single run does not establish eyebrows as the
  best region or prove that removing other regions is always beneficial; finish the other regions
  and repeat the main models with more seeds.
- **Gate vs concatenation:** FaST gains +0.42 BLEU-4 at 1× (0.30–0.57, p < 0.001) and
  +0.26 at 2× (0.12–0.39, p < 0.001). The controlled comparison supports gated fusion.
- **Non-manual forms:** question and negation values above are recall on the positive subsets.
  Overall accuracy is close to majority-class performance and is less informative here.

All gains are against matched models on our own split. Absolute translation quality remains low;
the predictions are often only topic-level. This is not a state-of-the-art claim.

**Run 5:** attach Version 4's output as the resume input, retain `isign-convert`, and continue
F_mouth and F_head from their checkpoints. F_eyes follows F_mouth in the GPU0 queue.

## Run 5 results: all facial regions (friend's Kaggle account, finished 5 Dec 2026)

Run 5 resumed from Version 4 and finished F_mouth, F_head and F_eyes. Every planned ablation is now trained.

| Model | BLEU-4 | chrF | ROUGE-L | BLEU-4 @2× | Question recall | Negation recall |
|---|---:|---:|---:|---:|---:|---:|
| B1_speedaug (no face) | 1.91 | 16.95 | 13.54 | 1.66 | 27 % | 47 % |
| F_eyes | 2.11 | 17.49 | 14.48 | 1.97 | 33 % | 50 % |
| F_head | 2.28 | 17.89 | 15.29 | 2.06 | 31 % | 53 % |
| **F_mouth** | 2.43 | **18.21** | 15.55 | **2.26** | 33 % | 50 % |
| **F_eyebrows** | **2.44** | 18.13 | **15.68** | 2.17 | 32 % | 51 % |
| FaST (all face, gated) | 2.07 | 17.20 | 14.26 | 1.96 | **35 %** | **55 %** |

Paired bootstrap, 1,000 rounds (`runs/runs_v2/significance_regions.json`):
- **Every region beats no face** (B1) at 1× and 2× (all p < 0.01). Mouth: +0.53 at 1×, +0.60 at 2×.
- **Ranking:** mouth ≈ eyebrows (tie, p = 0.44) > head (p = 0.02–0.04) > eyes ≈ full face (eyes vs FaST, p = 0.28).
- **Mouth and eyebrows beat the full face** at both speeds. Mouth: +0.36 at 1× and +0.30 at 2×, both p < 0.001.
- **Trade-off:** single regions give better BLEU-4, but the full face has the best question and negation recall. More face points add noise for content words but carry the grammar cues.
- **Next experiment:** a combined **mouth + eyebrows (+ head)** gated model, plus second seeds of F_mouth, F_eyebrows and FaST.

## Run 6 results: combined regions (friend's Kaggle account, 5 Dec 2026)

| Model | BLEU-4 | chrF | ROUGE-L | BLEU-4 @2× | Question recall | Negation recall |
|---|---:|---:|---:|---:|---:|---:|
| F_mouth | 2.43 | 18.21 | 15.55 | 2.26 | 33 % | 50 % |
| F_eyebrows | 2.44 | 18.13 | 15.68 | 2.17 | 32 % | 51 % |
| F_mouth_brows | 2.05 | 17.32 | 14.17 | 1.78 | 33 % | 47 % |
| **F_mouth_brows_head (final)** | 2.40 | 18.09 | 15.69 | 2.17 | **36 %** | **56 %** |
| FaST (all face) | 2.07 | 17.20 | 14.26 | 1.96 | 35 % | 55 % |

`runs/runs_v2/significance_combined.json`:
- **F_mouth_brows_head** ties with mouth and eyebrows (p = 0.66 and 0.73), beats FaST (+0.33 at 1×, +0.21 at 2×, p ≤ 0.007), and has the best question/negation recall. **It becomes the final model.**
- **F_mouth_brows is an outlier** (2.05; validation plateau 1.19 vs 1.3–1.4 for the others). This is likely seed variance, so seeds are essential.
- **Boundary/stream eval crashed** (IndexError on uids without a clip index). Fixed in commit 4def9a6. It runs in the next session for F_mouth_brows_head, FaST and B0.
- **B0_seed2 and FaST_seed2** paused after 3 epochs (they have `last.pt`). F_mouth_brows_head_seed2 is queued after B0_seed2.

## Run 7 results: second seeds and streaming (Gauri's account, 6 Dec 2026)

| Model | Seed | BLEU-4 1× | BLEU-4 2× | Drop at 2× | Question recall | Negation recall |
|---|---|---:|---:|---:|---:|---:|
| B0 | 42 | 1.80 | 1.53 | 15 % | 27 % | 42 % |
| B0 | 7 | **2.35** | 1.57 | 33 % | 25 % | 45 % |
| FaST | 42 | 2.07 | 1.96 | 5 % | 35 % | 55 % |
| FaST | 7 | 2.07 | 1.89 | 9 % | 34 % | 51 % |
| F_mouth_brows_head | 42 | 2.40 | 2.17 | 9 % | 36 % | 56 % |

**Honest reading** (`runs/runs_v2/significance_seeds.json`):
- **Normal speed is NOT a robust win.** B0 varies by seed (1.80 vs 2.35, p < 0.001); FaST is stable (2.07 both). Seed means: B0 2.08 vs FaST 2.07. The earlier "+15 %" and the 1× single-seed face gains are within seed variance. F-MBH ties B0 seed 7 at 1× (p = 0.28).
- **Robust across seeds:**
  - fast signing: FaST beats B0 at 2× by +0.39 and +0.32 (p < 0.001); F-MBH beats it by +0.60;
  - the drop at 2× is 5–9 % with the face vs 15–33 % without;
  - question and negation recall are higher with the face.
- **Streaming (F-MBH):** the learned boundary detector gives F1 85–92 % with pauses and 65–74 % with no pauses, vs 32–63 % for the pause rule; latency is 216–302 ms per sentence on a T4. The FaST and B0 streaming evals were cut by the time limit; they run next session.
- **The paper's story shifts** to: fast-signing robustness + non-manual grammar + streaming segmentation. The abstract has been rewritten accordingly.
- **Run 8:**
  - finish F_mouth_brows_head_seed2;
  - streaming for FaST and B0;
  - a third baseline seed is recommended, because B0 varies a lot.

## Run 8 results: third baseline seed, F-MBH seed 2, streaming for all (Gauri's account, 6 Dec 2026)

| Model (seeds) | BLEU-4 1× | BLEU-4 2× | Drop at 2× | Question recall | Negation recall |
|---|---|---|---|---|---|
| B0 (42, 7, 13) | 1.80 / 2.35 / 2.05 = 2.07 ± 0.27 | 1.53 / 1.57 / 1.54 = 1.55 ± 0.02 | 24 ± 9 % | 27 / 25 / 35 % | 42 / 45 / 47 % |
| FaST (42, 7) | 2.07 / 2.07 | 1.96 / 1.89 = 1.93 ± 0.05 | 7 ± 2 % | 35 / 34 % | 55 / 51 % |
| F_mouth_brows_head (42, 7) | 2.40 / 2.10 = 2.25 ± 0.21 | 2.17 / 2.04 = 2.11 ± 0.09 | 6 ± 5 % | 36 / 36 % | 56 / 57 % |

**Reading** (`runs/runs_v2/significance_seeds3.json`, all 12 face-seed × baseline-seed pairs):
- **2×: all 12 pairs favour the face model**, +0.32 to +0.64 BLEU-4, p < 0.001. This is the main robust claim.
- **1×: mixed:** 5 face wins, 4 ties, 3 baseline wins. Not a claim.
- **Negation recall is robust** (every face seed is above every baseline seed).
- **Question recall is NOT robust:** B0 seed 13 reaches 35 %. This claim was dropped from the abstract.
- **Streaming:** with the learned detector, at 2× with 0.8 s pauses the stream BLEU-4 is B0 2.75, FaST 3.35, F-MBH 3.58; with no pauses it is 2.16, 3.09, 3.04. The boundary detector is the same for all three.
- The paper now has a seed table (`tab:seeds`); the abstract uses mean ± std.

## Next

1. Done (6 Dec): laptop speed on an Apple M3 CPU (`islt/bench.py`, `runs/runs_v2/bench_cpu.json`): MediaPipe 20.4 ms/frame, boundary 0.6 ms/frame, so up to 47 fps; translator 180–241 ms per sentence.
2. Done: qualitative examples (27 negations kept by both F-MBH seeds and lost by all 3 B0 seeds, vs 3 the other way round; `tab:examples`). Done (run 9, Kaggle CPU): gate analysis for 9 models (`runs/runs_v2/*/gate_analysis.json`). Gate mean about 0.30; slightly higher on questions (9/9 models); negations shift which channels open; the gate closes with large face/head motion in models with outline points (r about −0.3). The paper has no TODOs left.
3. Verify the references; produce the Overleaf PDF.
4. Journal strength:
   - official WSLP split;
   - T5-base;
   - a second dataset;
   - optionally more seeds of the face models.
