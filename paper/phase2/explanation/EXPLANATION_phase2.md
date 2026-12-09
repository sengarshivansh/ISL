# FaST-ISL phase 2 (journal version): what it says and why we did it

_A plain-language companion to the **phase 2** paper `paper/phase2/paper_phase2_journal.tex`. Keep it updated whenever the phase 2 paper changes (see "Change log" at the end). PDF: `paper/phase2/explanation/pdf/paper_explanation_phase2.pdf`._

## Phase 2 at a glance

**What phase 1 is:** the frozen conference version (`paper/phase1_backup/`, git tag `phase1-conference`). It is our backup and primary presentation if phase 2 isn't finished in time.

**Goal of phase 2:** make the paper strong enough for a good journal (target: IEEE Access). It fixes the weaknesses listed in section 10 of this document.

**Planned additions (most important first):**

| # | Work | Weakness it fixes | Status |
|---|---|---|---|
| 1 | Comparable numbers: train on **ISLiM's per-clip split** (its sample IDs are released) | Low scores on our own split, so we can't compare with the state of the art | **DONE:** **done 8–9 Dec** (runs 11 + 12, two seeds): 4.82 vs ISLiM 5.85; face +0.71 on average, significant in all 4 seed pairs (p < 0.001). T5-base dropped for time |
| 2 | Natural-speed test: group real test clips by signing rate | "2× speed is artificial" | **DONE:** **done 8 Dec**; honest negative result (see 7.5b) |
| 3 | 3rd seed for the face models | Only 2 seeds | **DONE:** **done 8 Dec** (run 10); all main claims still hold |
| 4 | Second dataset (How2Sign, ASL) | One dataset only | planned |
| 5 | Human check of question/negation by an ISL interpreter | Automatic grammar labels | planned |

**Note on the official WSLP split (checked online, 7 Dec 2026):** the official WSLP 2026 validation and test sets have **hidden reference translations**, and all five official systems scored BLEU ≈ 0 on them. So no one can report normal BLEU on the "official split", and the papers we compare with used their own splits:
- **ISLiM (5.85 BLEU):** a random **per-clip** split, so sentences from the same video can sit in both training and test.
- **Dhamecha et al.:** a 10 % iSign holdout.
- **Ours:** a stricter **per-video** split, which partly explains our lower BLEU.

Our new plan for step 1 is to train our baseline and final model on **ISLiM's released split** too. That shows how much of the gap comes from the split, and it gives a direct comparison.

**What we found in ISLiM's released split (8 Dec 2026, no GPU needed):**
- **Their test set overlaps with their training set:** 98.2 % of their test clips come from a video that also has clips in their training set. In our split this is 0 %, because whole videos go to either training or test.
- **Their reference sentences are simplified before scoring:** lower case, no punctuation, numbers split into digits, rare words replaced by "unknown", and capitalised words in the middle of a sentence replaced by "person" (5 % of all test words become "person"). Simplified text is easier to match, so BLEU goes up.
- **How much the simplification alone is worth:** we scored our *existing* outputs both ways, without retraining. Our final model goes from 2.40 to 3.36 BLEU-4 and the baseline from 1.80 to 2.56, about +0.8 BLEU just from the scoring.
- **Code:** `python -m islt.islim_split stats|rescore --csv datasets/islim/isign_all_pose_stitch.csv` (our own re-implementation of their cleaning; it reproduces 99.8 % of their references).
- **Run 11** trains our baseline and final model on exactly their split and text. That gives a fair, like-for-like number next to their 5.85.

Each change made in phase 2 is explained in the matching section below **and** logged in the Change log.

---

**How to read this file:** it follows the paper section by section. For each part it says:

- **What the paper says**: in simple words.
- **Why we did it**: the reason for the decision.
- **Strength**: what makes it convincing.
- **Weakness / what a reviewer may ask**: and how we would answer.

---

## Phase 2 paper format: IEEE Access (from 8 Dec 2026)

The phase 2 paper now uses the **official IEEE Access LaTeX template** (`paper_phase2_access.pdf`). What changed compared with the earlier layout:
- **Header and author block:** IEEE Access style. Authors are in capitals with numbered affiliations, a corresponding author (Dr. Smriti Srivastava), and the date/DOI lines (IEEE fills these in after acceptance).
- **Abstract:** one paragraph of 150–250 words without abbreviations or references (IEEE Access rule). So "ISL" is written out, and "fps"/"CPU" became "frames per second"/"laptop processor".
- **Keywords:** in alphabetical order (IEEE Access rule).
- **Author biographies at the end:** IEEE Access requires them. They currently contain red **TODO** markers; each author must give their details (degree, interests). Photos are optional.
- **Funding footnote:** a red TODO. The team must confirm whether there was any funding.
- **Pipeline figure:** the same diagram, but pre-rendered as a PDF, because the drawing package (TikZ) clashes with the IEEE Access class.
- **How it is built:** with pdfLaTeX (installed via TinyTeX), because the IEEE Access class does not work with our earlier tool (tectonic).

The text, tables, numbers and figures are the same as in the previous version.

## 0. Glossary (read this first)

| Term | Meaning in simple words |
|---|---|
| **ISL** | Indian Sign Language. |
| **Continuous translation** | Translating whole signed sentences into English sentences, not single isolated signs. |
| **Keypoints / pose** | Instead of feeding raw video, we use MediaPipe to find body, hand and face points (x, y, z) in every frame. The model only sees these numbers. |
| **MediaPipe Holistic** | Free Google software that finds 33 body points, 21 points per hand and 468 face points in each video frame. |
| **iSign** | The big public ISL dataset (about 118k–127k video clips with English sentences). Our training and test data. |
| **WSLP 2026** | A 2026 workshop with shared tasks on sign language translation; most recent ISL papers are there. |
| **Non-manual markers** | Grammar shown with the face and head, not the hands: raised eyebrows (question), head shake (negation), mouth shapes. |
| **BLEU-4** | Standard translation score (0–100). It counts how many 1-, 2-, 3- and 4-word sequences of our output also appear in the correct sentence. On iSign all systems score low (under 10). |
| **chrF** | Like BLEU but on characters; more forgiving of small spelling or word-form differences. |
| **BERTScore** | A *meaning* score: an AI language model (RoBERTa) checks how close our sentence is in meaning to the correct one, so paraphrases still count. Rescaled so that 0 ≈ unrelated and 100 = identical. |
| **ROUGE-L** | Measures the longest common word sequence between output and reference. |
| **Baseline (B0)** | The "normal" system we compare against: body + hands only, like current ISL work. |
| **Ablation** | Removing or changing one part at a time to see how much that part matters. |
| **Seed** | The random starting number for training. Same model + different seed = slightly different result. Running several seeds shows whether a gain is real or luck. |
| **mean ± std** | Average over seeds ± standard deviation (how much the seeds disagree). |
| **Paired bootstrap / p-value** | A statistics test. We resample the 5,325 test sentences 1,000 times and check how often model A beats model B. p < 0.05 means "very unlikely to be luck"; p < 0.001 means "extremely unlikely". |
| **95% CI** | Confidence interval: the range where the true difference probably lies. If it does not include 0, the difference is significant. |
| **Recall (question / negation)** | Of all correct sentences that are questions (or contain "not"), how many our output also made a question (or negated). |
| **Boundary F1** | How well the system finds where one sentence ends and the next begins (0–100 %). |
| **Latency** | Delay between the end of a sentence and the English text appearing. |
| **Gate** | A learned "valve" that decides how much face information to let into the model at each moment. |
| **T5-small** | A pretrained English language model (from Google) that we use to write the English sentence. |
| **fps** | Frames per second. |

---

## Paper format (IEEE conference style, same as our group's earlier paper)

**What:** the paper copies the format of the team's earlier RVCE paper ("How Many Bits Does a Flow-Based Intrusion Detector Need?", `~/Downloads/paper_final.pdf`):
- IEEE conference template, two columns, no running header;
- four authors side by side with italic names:
  - **Dr. Smriti Srivastava**, Associate Professor, Computer Science and Engineering, R. V. College of Engineering, Bengaluru (smritis@rvce.edu.in);
  - **Gauri**, **Shivansh Shekhar** and **Surjojoti Som**, Electronics and Communication, RVCE;
- **"Abstract:"** and **"Index Terms:"** in bold italic with a colon, and the abstract text in bold;
- the Introduction ends with "This paper makes the following contributions:", the bullets, and a roadmap ("Section II covers…");
- Results use lettered subsections (A. Main Result Across Seeds, B. Ablations, …), and short headings are italic run-in text ("Data.", "Training.");
- captions read "Figure 1." and "Table 1." (Arabic numbers), with table captions above the tables;
- sections run Limitations → **Conclusion** → Ethics → References (small font).

**Why:** the group already used this format in a previous paper, so the two papers look consistent.

**New section: Conclusion (VII):** it sums up honestly: the gains are in fast signing, negation and live segmentation, not in normal-speed BLEU. It also lists future work: the official WSLP split, bigger decoders, a second sign language, a hand-annotated non-manual test set, and a Deaf user study.

**Before submission:** check the target venue's own template (for example `ieeeaccess.cls` for IEEE Access) and move the text over. The content stays the same.

---

## 1. Title

**What it says:** "FaST-ISL: Face-aware, Speed-robust, Streaming Translation of Continuous Indian Sign Language".

**Why:** the name lists our three ideas: **Fa** = face, **S** = speed, **T** = streaming/real-time. A reviewer sees the contribution from the title alone.

**Weakness:** "face-aware" suggests the face is the main win. After the seed experiments, the face's robust win is at **fast signing and negation**, not at normal speed. The title is still accurate, but the abstract must be (and is) careful.

---

## 2. Abstract

**What it says (short version):**

1. ISL uses the face for grammar, but all recent pose-based ISL translators ignore the face, use one signing speed, and need pre-cut clips.
2. We add (i) a gated face/head stream, (ii) speed robustness, (iii) a learned sentence-boundary detector for live signing.
3. Normal-speed BLEU changes a lot from seed to seed, so it does not separate the systems.
4. What holds across seeds (now **3 seeds for every main model**): at **2× speed** our final model gets 2.14 ± 0.09 BLEU-4 vs 1.55 ± 0.02 for the baseline; **all 18 seed-vs-seed comparisons are significant**; face models lose only 6–7 % at 2× instead of 24 %; they keep more negations (51–57 % vs 42–47 %).
4b. **New in phase 2:** on test clips that people sign fast *naturally*, the face does **not** help more than on slow clips. So we say the 2× result shows robustness to dropped frames, not yet to real fast signers.
5. Mouth and eyebrows are the most useful face regions; gate beats concatenation.
6. Learned boundary detector: F1 65–74 % without pauses (pause rule: 32–37 %).
7. Runs on a laptop CPU: up to 47 fps, 180–240 ms per sentence.

**Why it is written this way:** we first wrote "FaST improves BLEU by 15 %". Later, training the baseline with more seeds showed that this 15 % was within luck (one baseline seed scored 2.35, better than FaST). **We rewrote the abstract to claim only what survives all seeds.** This is honest and it protects us from a reviewer who reruns our code and finds a different number.

**Strength:** every number in the abstract is backed by multiple seeds and a significance test, except gate vs concat (marked "single seed").

**Weakness / reviewer may ask:**

- "Your absolute BLEU is very low (about 2)." Answer: all pose-based iSign systems are low; the original iSign baseline is 1.47. We compare against a matched baseline, and we say clearly we are **not** state of the art.
- "Why should I care about 2× speed?" Answer: real signers vary speed; fast or fluent signing is exactly where live systems fail; a deployed system must handle it.

---

**Phase 2 rewrite of the abstract (8 Dec):** IEEE Access allows at most about 250 words, and the old abstract had about 420. The new one (243 words) keeps only the headline numbers:
- the three seed-robust gains: 2× speed (18 of 18 pairs), negation, and meaning (BERTScore);
- the ISLiM-split result (4.82 vs 4.11, two seeds each), and that most of the gap to 5.85 comes from their split and text cleaning;
- the honest limit (no larger gain on naturally fast clips);
- streaming (boundary F1) and speed on a laptop.

Single-seed details (region ablation, gate vs concat) moved out of the abstract; they remain in Results.

## 3. Introduction

**What it says:** A real signer doesn't stop between sentences, doesn't sign at one fixed speed, and uses the face. Example: "You are going home." vs "Are you going home?" can have identical hands; only the eyebrows differ. Then three gaps found in the literature (face missing, speed fixed, no streaming) and our four contributions.

**Why:** a journal paper must show a clear **research gap**. We reviewed all WSLP 2026 papers plus recent ISL work; no pose-based system uses the face, and none tests speed or segments a live stream. Our contributions map one-to-one onto these gaps.

**Strength:** the gap is concrete and checkable (we name the papers).

**Weakness:** "We reviewed all papers" is a strong claim. (All references were checked on 7 Dec 2026; see section 4.) The contribution "non-manual evaluation" uses automatic tags (see Limitations).

**Careful wording (after the reference check):** we say "every recent **pose-based** ISL translator ignores the face", not "every ISL translator". One strong system (8.58 BLEU) works from raw RGB video, which contains the face implicitly, and it was tested on a 10k-sentence **subset** of iSign. The best pose-based result on the full test set is ISLiM's 5.85.

---

## 4. Related Work

**What it says:** four groups: ISL translation systems (all body+hands), real-time ISL systems (closed vocabulary or slow), non-manual feature work (other sign languages, or recognition only), speed perturbation (an old trick in speech recognition).

**Why:** to show (a) we know the field, (b) nobody has done our combination on ISL translation. Citing FEA-SLT (face for Chinese/German sign language) shows the idea works elsewhere, which makes testing it on ISL a sensible step, not a random guess.

**Reference check (7 Dec 2026):** every recent reference was opened on the ACL Anthology, arXiv, IEEE, Springer, Nature or ACM pages, and the authors, titles, venues and numbers were corrected. What changed:

- **Removed** a 2026 arXiv review on low-resource sign languages: arXiv **withdrew** it for not meeting its quality standards. A withdrawn paper must not be cited.
- **Corrected:** the motion-aware paper's 8.58 BLEU is from **video** on a **10k subset**, not the full iSign set from pose. The text now says so.
- **Corrected the title** of the ISL-CA paper (Scientific Reports); its 6.53 s response time is confirmed.
- **Added a fair point:** ISLiM runs a clip in about 0.4 s on a phone CPU. It is fast, but it still needs pre-cut clips, so our "no live segmentation" gap still holds.
- **Completed** all author lists, pages and DOIs; no "VERIFY" notes are left.

**Weakness:** reviewers may name a paper we missed. Do one more quick literature search right before submission.

---

**Added in phase 2 (8 Dec): comparison table (Table 1) and a 5th contribution.**
- **Table 1** lists the closest ISL systems with columns *Face / Speed test / Live stream / Output / BLEU (split)*. A reviewer sees at a glance that only our system covers all three gaps. The BLEU column states each paper's own split, because those numbers can't be compared directly. Dhamecha et al. get "--" because their BLEU scale is unclear; we didn't want to guess.
- **New contribution in the Introduction:** our evaluation study (seeds, BERTScore, natural signing rate, ISLiM-split comparison). This is now a real contribution of the paper, not just a check.

## 5. Method

### 5.1 Input features (five streams)

**What it says:** from MediaPipe we take body, both hands, and **152 of the 468 face points** (lips, eyes, eyebrows, face outline, nose). We build five "streams": body, hands, face, head pose (6 numbers), and "present" flags (was each part detected?). Each stream is normalised (centred and scaled) and we add the frame-to-frame difference (motion).

**Why each choice:**

- **Keypoints instead of raw video:** much smaller, faster, works on a laptop, privacy-friendly (no images stored), and it is what iSign provides.
- **152 face points, not 468:** the full mesh is mostly cheeks and forehead, which carry little grammar. The chosen regions are the ones linguists say matter.
- **Normalising:** so a person sitting closer to the camera or to the left gives the same numbers.
- **Face relative to the face centre:** so the face stream captures **expression**, not where the head is. Head position is captured separately by the head-pose stream.
- **Motion (x_t − x_{t−1}):** signs are movements; giving the speed explicitly helps the model.
- **"Present" flags:** MediaPipe sometimes loses a hand; the model must know "missing" ≠ "hand at position 0".

**Weakness:** MediaPipe face points are noisy when hands cover the face, which happens often in ISL (Limitations).

### 5.2 Gated face fusion

**What it says:** body+hands become one vector m, face+head another vector f. A gate g (numbers between 0 and 1) decides how much of f is added: h = m + g × f. The gate starts mostly closed.

**Why:**

- Most of the time the face carries no grammar; only sometimes (a question, a "not") does it matter. A gate lets the model **open the face channel only when needed**, instead of mixing noisy face points into everything.
- **Starts closed** so early training is like the baseline, and the face is only used if it really helps.
- **Head pose gets its own projection:** 6 head numbers next to 304 face numbers would be drowned out. In our synthetic test, negation (head shake) only worked after this change.

**Evidence:** gate 2.07 vs concatenation 1.64 BLEU-4 (p < 0.001).

**Weakness:** gate vs concat has only **one seed**. And we have not yet shown *when* the gate opens (the "Gate behaviour" TODO; needs one Kaggle run).

### 5.3 Speed-robust encoder

**What it says:** three parallel temporal convolutions look at motion at three time scales (dilations 1, 2, 4), then a Transformer. During training, half of the clips are randomly sped up or slowed down (0.5× to 2×).

**Why:** if a sign is made twice as fast, a single-scale filter misses it; multi-scale filters still match. Random speed changes in training (like speeding up audio in speech recognition) teach the model that speed doesn't change meaning.

**Evidence:** at 2× the face models lose 6–7 %; the baseline loses 24 %.

**Weakness:** augmentation costs a little at normal speed (FaST without augmentation scored 2.21 vs 2.07). We state this trade-off openly.

### 5.4 Decoder (T5-small)

**What it says:** the encoder output is fed into a pretrained T5-small, which writes the English sentence. Beam search with beam 4; repeated 3-word phrases are blocked.

**Why:** iSign is small for learning English from scratch; a pretrained language model already "knows" English. A WSLP 2026 paper (Dhamecha et al.) used T5 too, so our results are comparable. T5-small keeps it fast enough for a laptop.

**Weakness:** T5-base or larger could score higher; this is listed as journal work.

### 5.5 Keeping the decoder grounded (word dropout + contrastive loss)

**What it says:** the first baseline ignored the video and wrote generic sentences ("Page number 76"). Two fixes: hide 25 % of the previous words during training (word dropout), and an extra loss that pulls each video's encoding close to its own sentence (InfoNCE contrastive loss). Baseline went from 0.84 to 1.80 BLEU-4.

**Why:** a strong language model can "cheat" by guessing typical sentences. Hiding words forces it to look at the signing; the contrastive loss forces the encoder to produce sentence-specific features.

**Strength:** applied to **every** system, so comparisons stay fair.

### 5.6 Streaming segmentation

**What it says:**

- **Pause rule (baseline):** cut a sentence when the hands are still for 0.6 s.
- **Why it fails:** at 2× speed a 0.8 s pause becomes 0.4 s and is missed; fluent signers don't pause at all.
- **Learned detector:** a tiny network (0.4M parameters, GRU) predicts frame by frame "did a sentence just end?". It looks 0.3 s ahead. Trained on joined iSign sentences with random speed and random (often zero) pauses.

**Why:** live translation needs sentence boundaries; nobody in ISL had addressed it. A learned detector learns real end-of-sentence cues (hand positions, head movement) instead of relying on pauses.

**Strength:** F1 65–74 % with no pauses vs 32–37 % for the pause rule; 85–92 % with pauses at every speed.

**Weakness:** the test streams are made by joining clips from the same video, not real uninterrupted signing (Limitations).

---

## 6. Experimental setup

**Data:** iSign v1.1, 127,237 clips, of which 126,846 have an English sentence (the earlier text said all 127,237 did; corrected on 8 Dec, the results don't change because the code always skipped empty sentences). We split **by source video** (90/5/5 %), so no test sentence comes from a video seen in training: 115,577 / 5,944 / 5,325 clips from 5,501 / 282 / 275 videos.
*Why:* if the same video's sentences are in both train and test, the model can memorise the signer and topic, and results look better than they are. Video-disjoint splitting is stricter and more honest.
*Weakness:* it is our own split, not the official WSLP split, so numbers are not directly comparable with WSLP leaderboards. Running on the official split is planned journal work.

**Systems:** B0 (baseline), B1 (+ speed), F-* (+ one face region), FaST (+ full face, gated), FaST-concat, FaST without augmentation.
*Why:* each system changes **one thing**, so every difference can be traced to one cause (ablation design).

**Training:** same optimiser, batch, epochs for everyone; best validation checkpoint; on Kaggle T4 GPUs.
*Why:* fairness: only the tested component differs.

**Metrics:** BLEU-4, chrF, ROUGE-L; plus tests at 1.5× and 2× speed; question/negation accuracy and recall; streaming boundary F1 and latency.
*Why recall and not just accuracy:* only about 3 % of test sentences are questions and 10 % negations. A model that never asks questions still gets about 97 % "question accuracy". Recall shows whether questions/negations are actually produced.
*Weakness:* tags come from English text ("?" and words like "not"), not from annotating the signing.

---

## 7. Results

### 7.1 Main result: what holds across seeds (+ Table "Seed variation")

**What it says:** we trained the baseline, FaST and the final model (F-MBH) **3 times each** (seeds 42, 7, 13), and compared every face-model run with every baseline run (18 comparisons). (Phase 1 had only 2 seeds for the face models and 12 comparisons; the third seeds came from run 10 on 8 Dec.)

**Three results hold in all 18 comparisons:**

1. **Fast signing (2×):**
   - baseline 1.55 ± 0.02 BLEU-4;
   - FaST 1.95 ± 0.05;
   - final model 2.14 ± 0.09;
   - all p < 0.001;
   - the baseline loses 24 % of its score when signing is twice as fast, the face models only 6–7 %.
2. **Negation:** every face run keeps more "not" sentences (51–57 %) than every baseline run (42–47 %).
3. **Streaming:** on continuous signing at 2×, the face models also lead (3.35 and 3.58 vs 2.75).
4. **Meaning (BERTScore, added 8 Dec):** at 2× the final model beats every baseline run in meaning too (9 of 9 comparisons; 27.59 vs 26.46). At normal speed it is ahead on average (8 of 9). The full-face model is only slightly ahead.

**Why we added BERTScore:** BLEU only counts exact word matches. At low scores like ours, reviewers ask "does the meaning improve, or just the wording?". BERTScore answers that with an open-source model, with no humans needed. We did **not** use COMET (another popular metric), because it needs the *source sentence* as text, and our source is a sign video.

**Interesting side result:** in meaning terms, all models lose only 2–3 % at 2× (BLEU loses 6–24 %). So at 2× the models mostly lose exact wording, not the content.

**Two results that do NOT hold, and the paper says so:**

- **Normal-speed BLEU:** the seeds differ too much (the baseline ranges from 1.80 to 2.35). Of the 18 comparisons, 8 favour the face model, 6 are ties and 4 favour the baseline, so **no claim** is made. (The final model is ahead *on average*, +0.21 BLEU-4, but not against every baseline run.)
- **Question recall:** one baseline seed is as good as the face models.

**Why it is written this way:** this paragraph used to say "+15 % BLEU" from a single run. More seeds showed that number was partly luck. A paper should **lead with what is solid**, so the section now opens with the seed-robust results. The single-run numbers moved to an "Ablations (single seed)" paragraph.

**Strength:** the strongest, most defensible section of the paper. Admitting the failed claims makes reviewers trust the rest.

**Weakness:** 3 seeds is the usual minimum; more would be better. Fixed in phase 2: the face models now have 3 seeds like the baseline, so this weakness is mostly gone.

**What changed with the third seed (8 Dec):** the numbers moved only slightly (2.11 → 2.14 and 1.93 → 1.95 at 2×), and every claim survived. The negation example count went down from 27 to 17, because now *all three* final-model runs must keep the "not"; it is a stricter test. Two old examples in the table failed the stricter test, so we replaced them with sentences where all 3 + 3 runs agree.

### 7.2 Ablations (single seed)

**What it says:** the component-by-component comparisons (B0 vs B1 vs FaST vs FaST w/o aug) use one run each, so differences under about 0.3 BLEU-4 at normal speed are called **inconclusive**. Still clear with one seed:

- adding the face helps at 2× (+0.30, p < 0.001), which agrees with the multi-seed result;
- speed augmentation is a **trade-off**: slightly worse at normal speed, clearly better at 2×. We keep it because real signing is often fast.

**Why:** ablations show *which part* causes the effect, but training every variant 3 times would cost too much GPU time. So we label them clearly as single-seed.

### 7.3 Which facial region matters?

**What it says:** each region added alone helps (all beat no-face, p < 0.01). Mouth ≈ eyebrows > head > eyes ≈ full face on BLEU. Full face is best for grammar (recall). Combining mouth + eyebrows + head (F-MBH) gets both: good BLEU and the best recall → our **final model**. Mouth+eyebrows (without head) was an odd low result, probably seed luck.

**Why:** reviewers always ask "which part of the face matters?". It also matches linguistics: mouthing helps tell similar signs apart; eyebrows mark questions; head shakes mark negation.

**Weakness:** single seeds for most region models; differences under about 0.3 BLEU-4 should not be over-interpreted (we say so).

### 7.4 Gate versus concatenation

**What it says:** gate 2.07 vs concat 1.64 (normal), 1.96 vs 1.70 (2×), both p < 0.001.

**Why:** proves the gate design is better than the obvious simple alternative.

**Weakness:** one seed. The gap (0.42) is larger than typical seed noise (about 0.3), which helps, but a second seed would be stronger.

### 7.5 Fast signing

**What it says:** speed augmentation alone barely helps; face alone makes speed robustness **worse**; only face + augmentation together are robust. Likely reason: facial movements are short and vanish when frames are skipped, unless the model saw sped-up faces in training.

**Why it matters:** this interaction is an interesting scientific finding, not just a number.

### 7.5b Naturally fast signing (new in phase 2, 8 Dec)

**What it says:** our 2× test speeds up a video by skipping frames, which is not how real people sign fast. So we checked the real test clips. We measured how fast each clip is signed (seconds of video per English word, and how fast the wrists move) and split the 5,325 clips into three equal groups: slow, middle and fast. Then we compared the baseline and the face models inside each group, averaged over the 3 seeds.

**Result (honest):**
- The final model (F-MBH) beats the baseline in **every** group on chrF (+0.30, +0.47, +0.41), and on BLEU-4 in the middle and fast groups.
- But the gain in the fast group is **not bigger** than in the slow group (difference +0.09 BLEU-4, not significant). The wrist-speed grouping gives the same answer.
- The full-face model shows no reliable gain in any group.

**What we conclude in the paper:** the big 2× advantage shows the face models are robust to **dropped frames**. Whether they are better for **genuinely fast signers** is not proven, because iSign has no recordings of the same sentence signed at different speeds. This is also stated in the Limitations.

**Why we did it:** a reviewer would say "2× is artificial". We tested it ourselves instead of waiting for the reviewer.

**Strength:** it turns a hidden weakness into a stated, measured limitation. It also shows the final model's gain is spread across all signing rates, not just in one group.

**Weakness / reviewer may ask:** "So your speed claim is weaker?" Answer: yes, and we narrowed the wording. The claim is now "robust to temporal resampling", which is exactly what we measured. A test set with natural fast signers (for example, recorded with the ISL teacher) is future work.

**Code:** `python -m islt.natural_speed runs/runs_v2` → `runs/runs_v2/natural_speed.json`.

### 7.5c Comparison with ISLiM's split (new in phase 2, 8 Dec)

**What it says:** ISLiM (5.85 BLEU-4) is the best pose-based iSign system, so a reviewer will ask why we score about 2.3. The section explains two reasons, both measured:
1. **Their test clips mostly come from videos also used in training** (98.2 %). Ours never do.
2. **Their reference sentences are simplified before scoring** (lower case, no punctuation, "unknown", "person"). Scoring our existing outputs their way already adds about 0.8 BLEU (final model 2.40 → 3.36).

The intro sentence about "5.85" now also says it was measured on a per-clip split with simplified text.

**Runs 11 and 12 (8–9 Dec), Table "ISLiM split":** we trained our baseline and final model on *exactly* their split and text, twice each (seed 42 in run 11, seed 7 in run 12). The table shows the average of the two runs ± how much they differ.

| | Normal speed | 2× speed | Drop at 2× |
|---|---|---|---|
| ISLiM (their paper) | 5.85 | – | – |
| Our baseline (body + hands) | 4.11 ± 0.10 | 2.93 ± 0.10 | 29 % |
| **Our final model (with face)** | **4.82 ± 0.09** | **4.07 ± 0.10** | **16 %** |

Single runs: baseline 4.04 / 2.86 (seed 42) and 4.18 / 3.00 (seed 7); final model 4.88 / 4.14 (seed 42) and 4.75 / 4.00 (seed 7).

What this tells us:
1. **Most of the gap to ISLiM comes from how they test.** On our split we get 2.40; on theirs 4.82 (average of two runs). About 1 point remains, possibly from their bigger encoder and their 10× longer training (200 vs 20 epochs).
2. **The face helps a lot on this split:** we compared every face run with every baseline run (2 × 2 = 4 pairs, at two speeds = 8 tests). The face wins all 8, each with p < 0.001: +0.57 to +0.84 BLEU at normal speed and +0.99 to +1.29 at 2×. On our own split, the normal-speed gain was within run-to-run luck; here it is clear. A likely reason: in their split the test signers were also seen in training, so the model can use person-specific facial cues. That's why we say their split measures *in-domain* performance and ours measures *new recordings*.
3. **Fast signing again:** the baseline loses 29 % at 2×, our model only 16 %.
4. **Negation:** 57 % vs 54 % at normal speed, 56 % vs 52 % at 2× (averages of two runs). Question recall can't be measured, because their simplified text has no "?".
5. **Meaning (BERTScore):** our final model 18.58 vs baseline 16.40 (normal speed), 17.42 vs 15.02 (2×); the face wins all 8 run pairings, each p < 0.001. (These numbers are lower than on our split because the simplified text without punctuation changes this score; compare models only within one split.)
6. **A side note:** both models write the word "person" about twice as often as the references do. It's a cheap way to score points on simplified text; we mention it so readers know.

**Weakness:** two runs (seeds) per model on this split, against three on our own split. Run 12 removed the bigger worry (one run only): the second runs landed within 0.15 BLEU of the first, and every face run beats every baseline run. A reviewer could still ask for a third seed, but the result no longer rests on one lucky run.

**Why we did it:** without this, a reviewer sees "2.3 vs 5.85" and concludes our model is worse. With it, the reader sees that the two numbers measure different things.

**Strength:** every claim is measured from ISLiM's own released files; we don't guess.

**Weakness / reviewer may ask:** "Maybe ISLiM is simply better?" Answer: run 11 tests that directly. If ISLiM is still higher on its own split, we will say so honestly.

### 7.6 Non-manual grammar + Table "Examples"

**What it says:** accuracy hardly changes (most sentences are statements), so we look at recall. Across all seeds: in 17 negated sentences all three final-model runs keep "not" and all three baselines lose it; only 3 cases go the other way. The table shows 4 examples, including one where "not" is right but the rest of the sentence is wrong.

**Why show a failure example:** reviewers distrust papers with only perfect examples. Showing that content words are still often wrong is honest and matches the low BLEU.

### 7.7 Gate behaviour

**What we did:** we ran the 9 face models over all test clips and recorded how open the gate was at every frame (0 = face blocked, 1 = face fully let in). This ran on a Kaggle CPU, with no training.

**What we found (simple version):**

1. **The gate is "partly open"**, about 0.30 on average. Out of 256 channels, only about 30–50 are mostly open. So the model uses *some* face information all the time, not all or nothing.
2. **Questions:** the gate is slightly **more open** in question sentences, in all 9 models. In 8 of the 9 this is statistically significant. This fits the idea that eyebrows/face matter for questions.
3. **Negations:** on average the gate is slightly **more closed** in "not" sentences. That surprised us. Looking channel by channel, about 20–40 channels open **more** on negations while about 70–140 close. So for negation the model changes **which** face channels it uses, not how much face it uses overall.
4. **Over time:** in models that include the face outline and nose (FaST, F-MBH, F-head), the gate **closes when the face or head moves a lot** (correlation about −0.3). Models with only the mouth, eyes or eyebrows don't show this. Our reading: big jumps of the outline points often mean tracking errors (fast head turns, hands covering the face), so the gate may be acting as a **noise filter**. This is a hypothesis; we did not test it directly.

**Why we did it:** reviewers will ask "does the gate actually do anything sensible, or is it just extra parameters?" This analysis opens the "black box".

**Strength:** consistent across 9 models and 2 speeds; honest about the surprising negation result.

**Weakness / reviewer may ask:**

- "The effects are tiny (about 0.01 on 0.30)." True; we say so and describe the gate as a "channel-selective mixer", **not** an "on/off grammar switch".
- "Is the noise-filter idea proven?" No. A check would be to correlate the gate with MediaPipe face-detection confidence or with hand–face overlap. That is possible future work.
- "Could sentence length or topic explain the negation difference?" Possibly; we did not control for it.

### 7.8 Streaming + laptop speed

**What it says:**

- Learned detector clearly beats the pause rule (numbers in section 5.6).
- With the same segments, the face models keep their lead at 2× (stream BLEU-4: baseline 2.75, FaST 3.35, final 3.58).
- On an Apple M3 laptop CPU: MediaPipe 20 ms + detector 0.6 ms per frame (up to 47 fps; the model needs only 10 fps); translating a sentence takes 180–240 ms.

**Why we measured on a laptop CPU:** the claim "real-time" must hold on normal hardware, not only on a Kaggle GPU. The speed test used a webcam video of random hand movements; for speed this is fine because timing does not depend on which signs are made.

**Weakness:** one laptop only; no measurement on a low-end phone or older PC.

### 7.9 Sanity check on synthetic data (Appendix)

**What it says:** before using real data we built a fake sign language where questions are shown **only** by eyebrows and negation **only** by a head shake. The face model got these 100 % right; the no-face model was at chance.

**Why:** proves the code works as designed. If the face model failed here, a bug would be the cause, not ISL. We say clearly these numbers test the implementation, not ISL.

---

## 7.10 Figures (added 7 Dec 2026)

The paper now has four figures. Each shows one main point at a glance, so a reviewer who only skims still sees the key results.

| Figure | What it shows | Why it is there |
|---|---|---|
| **Fig. 1: Pipeline** (architecture diagram) | Camera → MediaPipe → manual stream (body, hands) and non-manual stream (face regions, head pose) → **gate** → multi-rate conv → Transformer → T5 → English text and speech. Below it, the boundary detector cuts the live stream into sentences. | Reviewers expect an overview diagram; it explains the whole system in 10 seconds. |
| **Fig. 2: Speed robustness** (line chart) | BLEU-4 at 1×, 1.5× and 2× speed; mean ± std over 3 seeds for the baseline, full face and final model. | Our **strongest, seed-robust** result: the baseline drops to 1.55 at 2×, the face models stay at 1.95–2.14. |
| **Fig. 3: Face regions** (bar chart) | BLEU-4 at 1× and 2× for no face, each single region, the full face, and mouth+brows+head. | Shows at a glance that every region helps and that mouth and eyebrows help most (single seed; the caption says so). |
| **Fig. 4: Sentence boundaries** (bar chart, 3 panels) | Boundary F1 of the pause rule vs the learned detector, for 0.8 s, 0.4 s and no pauses, at 3 speeds. | Shows clearly why the learned detector is needed: the pause rule collapses with fast or pause-free signing. |

**Design choices:**
- the colours are colour-blind-safe (checked with a validator);
- every bar and line end carries its number, so the charts also work in black and white;
- each chart has a single y-axis.

The charts come straight from the result files, via `python -m islt.figures runs/runs_v2 --out paper/figs`, so they can't drift from the tables.

**Possible future figures:** a per-frame plot of the gate over one example sentence (needs per-frame data from Kaggle), and a seed-scatter of negation recall.

---

## 7.11 Discussion (new section, added 8 Dec)

Journals expect a Discussion that interprets the results instead of only listing them. Ours has four parts:
1. **What the face adds:** on unseen videos it helps with dropped frames, negation and meaning at 2×. On ISLiM's split (same signers in train and test) it helps a lot even at normal speed. Our reading: face cues are partly grammar (which transfers to new videos) and partly signer-specific (which helps when the signer is known).
2. **How iSign results should be reported:** three choices change scores as much as model design does: per-clip vs per-video split, text cleaning, and single vs several runs. We recommend papers state these, which makes our paper useful to the whole field, not just to us.
3. **Practical use:** real-time on a laptop and no pauses needed, but quality (BLEU 2–5) is still too low for high-stakes use.
4. **Threats to validity:** one dataset, artificial 2× test, automatic grammar labels, BERTScore depends on an English model, fewer seeds for some experiments.

**Why:** point 2 turns our ISLiM analysis into a contribution reviewers value. Point 4 shows we know our weak spots.

## 8. Limitations

**What it says:** noisy face keypoints under occlusion; automatic grammar tags; joined-clip streams; the 2× test only drops frames, and on naturally fast clips the face gain is not larger (added in phase 2); iSign is research-only; no Deaf user study yet.

**Why have this section:** most venues require it, and listing weaknesses ourselves stops reviewers from treating them as hidden flaws.

---

## 9. Ethics

**What it says:** build with Deaf communities; demo runs locally and only sends keypoints; it is a research prototype, not a replacement for interpreters.

**Why:** sign language technology has a history of being built without Deaf input; reviewers check this.

---

## 10. Overall strengths and weaknesses (one-page summary)

**Strengths**

1. Clear, checked research gap (face, speed, streaming), all three addressed.
2. Robust main claims with multiple seeds and significance tests.
3. Honest reporting: failed claims (question recall, normal-speed BLEU) are stated, not hidden.
4. Clean ablations: each system changes one thing.
5. A working real-time system on a laptop CPU.
6. An analysis of what the gate does, consistent across 9 models.

**Weaknesses (and plan)**

1. Low absolute BLEU (about 2 on our strict split; 4.82 on ISLiM's split vs their 5.85) → not claiming state of the art; the ISLiM comparison shows most of the gap comes from the split and text cleaning.
2. Our own video-disjoint split → add the official WSLP split.
3. Few seeds for some ablations → main models now have 3 seeds each (done 8 Dec); single-region ablations still have 1 seed and the ISLiM-split runs 2 (done 9 Dec).
7. **New (8 Dec):** the speed claim holds for frame-dropping, but not (yet) for natural fast signing → wording narrowed; a test set of real fast signing is future work.
4. Automatic grammar tags, no user study → annotated subset and a Deaf user study as future work.
5. Done: the "Main result" section now leads with the seed-robust results; the single-seed ablations are labelled as such.
6. The gate analysis shows small effects and an unproven noise-filter hypothesis → the paper words it carefully; a direct test (gate vs face-tracking confidence) is possible future work.

---

## Change log (phase 2)

_Add one line every time the phase 2 paper changes: date, what changed, why._

- **7 Dec 2026:** phase 2 started as an exact copy of phase 1. No content changes yet.
- **7 Dec 2026:** plan revised. The official WSLP test answers are hidden, so step 1 now compares on ISLiM's per-clip split instead. Run 10 prepared on the user's own Kaggle account (Gauri's GPU quota is used up): third seeds of FaST and F-MBH, plus test-clip statistics for the natural-speed analysis.

- **8 Dec 2026:** run 10 finished. Third seeds (seed 13) of FaST and F-MBH added: abstract, Main Result, seed table, Fig. 2, negation count (27 → 17, stricter: all three seeds) and two example rows replaced. All 18 seed pairs at 2× significant (p < 0.001). New section "Naturally Fast Signing" (honest negative result: no larger face gain on naturally fast clips), plus Limitations and Conclusion wording. New code: `islt/natural_speed.py`.
- **8 Dec 2026:** ISLiM split analysed (98.2 % of their test clips share a video with their training clips; their text simplification alone adds about 0.8 BLEU to our scores). Run 11 prepared: B0 and F-MBH trained on their split. T5-base dropped because of the deadline. No paper text changed yet; the paper section comes after run 11.
- **8 Dec 2026 (later):** paper section "Comparison With ISLiM's Split" added (98.2 % video overlap; +0.8 BLEU from their text simplification alone); intro sentence about 5.85 qualified. Run 11 numbers will be added when it finishes.
- **8 Dec 2026 (evening):** run 11 results added: new Table "ISLiM split" (B0 4.04, F-MBH 4.88, ISLiM 5.85), face gain +0.84 / +1.29 at 2× (p < 0.001); abstract and conclusion updated.
- **8 Dec 2026 (night):** BERTScore (meaning-based score) added to Metrics, Main Result (iv) and the ISLiM section. The final model wins at 2× in all 9 seed pairs; on ISLiM's split +2.8 (p < 0.001). COMET deliberately not used (needs a text source). New code: `islt/semantic.py`.
- **8 Dec 2026 (night, 2):** journal-length content: abstract shortened to 243 words (IEEE Access limit ~250); comparison table of related systems (Table 1); 5th contribution (evaluation study); new Discussion section; data paragraph corrected (126,846 clips have a sentence, not 127,237) and split sizes added. Next: move everything into the IEEE Access template once downloaded.
- **8 Dec 2026 (night, 3):** paper moved into the official IEEE Access template (`paper_phase2_access.tex`, 10 pages). TODOs for the team: funding footnote and author biographies.
- **9 Dec 2026:** run 12 (second seeds, seed 7, on ISLiM's split) added. Table "ISLiM split" now shows the mean ± std of two seeds (B0 4.11, F-MBH 4.82); the face wins all 8 seed-pair tests on BLEU-4 and all 8 on BERTScore (p < 0.001). Abstract, ISLiM section, related-systems table, Discussion and Conclusion updated. Files: `runs_v2/significance_islim_2x2.json`, `significance_bertscore_islim_2x2.json`.
- **9 Dec 2026 (evening):** visual slide version of this explanation added: `pdf/FaST-ISL_visual_explanation.pdf` (36 slides; source `slides/build_slides.py`). Same content, with diagrams and charts; every short form written out in brackets on each slide.
- **9 Dec 2026 (later):** the ± values in the ISLiM table now use the sample standard deviation, like every other table in the paper (for example 4.82 ± 0.09 instead of ± 0.07). Averages unchanged.

## Phase 1 history (for reference)


- **7 Dec 2026 (format and authors):**
  - format matched to the group's earlier paper (`paper_final.pdf`): IEEE conference style, 4-author row, "Abstract:"/"Index Terms:", lettered result subsections, "Figure n."/"Table n." captions, contributions with a roadmap, and a new Conclusion section;
  - authors: Dr. Smriti Srivastava (first), Gauri, Shivansh Shekhar, Surjojoti Som.

- **7 Dec 2026 (figures):** added Fig. 1 (pipeline diagram, TikZ), Fig. 2 (BLEU-4 vs speed, mean ± std over seeds), Fig. 3 (face-region ablation), Fig. 4 (boundary F1, pause rule vs learned). Why: a journal paper needs visual evidence; each figure shows one main claim.

- **7 Dec 2026 (format):**
  - paper converted from the ACL conference template to the IEEE journal template (IEEEtran): numbered citations, Index Terms, captions above tables, "Section" cross-references, author placeholders;
  - the main table now has readable row names (for example "B0, seed 7") and marks F-MBH as the final model.
  - Why: the target venue is an IEEE journal.

- **7 Dec 2026 (references):**
  - all recent references checked online and corrected;
  - withdrawn arXiv review removed;
  - 8.58 BLEU correctly described as video on a 10k subset;
  - "pose-based" added to the abstract's gap claim;
  - ISLiM's phone latency mentioned;
  - "24 papers" changed to "all papers".
- **7 Dec 2026:**
  - Results section restructured: "Main result" now leads with the seed-robust results (2×, negation, streaming) and states what doesn't hold (normal-speed BLEU, question recall);
  - the old "+15 %" single-seed paragraph and the separate "Run-to-run variance" paragraph merged into it;
  - single-seed comparisons moved into a paragraph titled "Ablations (single seed)".
  - Why: lead with what is solid; avoid a claim the seeds contradict.

- **6 Dec 2026 (night):**
  - gate-behaviour paragraph filled (Kaggle CPU run, 9 models, `gate_analysis.json`);
  - the gate opens slightly more on questions; negations shift which channels open; the gate closes during large face/head motion in models with outline points;
  - the paper has no TODOs left.
- **6 Dec 2026:** explanation file created, covering the paper as it stands (after run 8, laptop speed test and qualitative examples).
- **6 Dec 2026 (earlier the same day):**
  - abstract rewritten to mean ± std over seeds, because the third baseline seed confirmed that normal-speed BLEU varies too much;
  - question-recall claim removed, because one baseline seed reached 35 %;
  - seed table added;
  - streaming comparison for all three models added;
  - laptop speed (47 fps, 180–240 ms) added;
  - negation example table added.
