# How to read this guide

This guide explains **the whole FaST-ISL project** for someone who knows nothing about it: what we built, how it works, why every decision was made, what we found, and what is still left.

- **Part A (sections 1–3)** gives the big picture and the background knowledge you need. If you are new to machine learning or sign language, start here.
- **Part B (sections 4–7)** explains the data, the system and the experiments step by step.
- **Part C (sections 8–9)** gives all the results, honestly, including what did *not* work.
- **Part D (sections 10–13)** covers the paper, how the work was done, every important decision, likely reviewer questions, and what is left.
- **Part E (sections 14–15)** is a map of the code and a glossary. Look up any word you don't know there.

Numbers in this guide come from our result files (`runs/runs_v2/`) and the paper as of 8 December 2026.

---

# PART A: THE BIG PICTURE

# 1. The project in one page

**Goal.** A deaf person signs in **Indian Sign Language (ISL)** in front of an ordinary camera. Our software turns the signing into **English text** and then reads it aloud (**speech**), live, sentence by sentence.

**Name.** **FaST-ISL** = **Fa**ce-aware, **S**peed-robust, s**T**reaming translation of **ISL**. The three words in the name are our three main ideas:

| Idea | The problem with existing ISL translators | What we do |
|---|---|---|
| **Face-aware** | They use only the body and hands, and throw away the face. But ISL uses the face for grammar: raised eyebrows can turn a sentence into a question, a head shake can mean "not". | We add the face and head as a separate input, with a learned **gate** that decides how much face information to let in. |
| **Speed-robust** | They are trained and tested at one signing speed only. Real people sign at different speeds. | We train the model on sped-up and slowed-down signing, and test it at 1.5× and 2× speed. |
| **Streaming** | They translate clips that someone has already cut into single sentences. A real conversation is one long stream with no cuts. | We built a small **sentence-boundary detector** that finds where each sentence ends in a live stream, even when the signer does not pause. |

**Main results (simple version).**

1. When signing is twice as fast, our final model keeps almost all its quality, while the body-and-hands baseline loses about a quarter. This holds in **every** comparison across repeated training runs.
2. Our model keeps "not" (negation) in more sentences.
3. Our model is closer in **meaning** to the correct sentence, measured by an AI meaning score (BERTScore).
4. Our sentence-boundary detector works even without pauses, where a simple pause rule fails.
5. The whole system runs in real time on a normal laptop, without a graphics card.
6. We showed that the best published ISL score (ISLiM, 5.85 BLEU) was measured in an easier way than ours. On their own test setup we get 4.82 (average of two runs), and most of the gap between us comes from how they tested.

**What we are honest about.** Translation quality is still low for every ISL system in the world (ours included), so this is a research prototype, not a product. At normal signing speed, our improvement is not reliable on our strict test. And our "fast signing" test is artificial (we skip frames), so we cannot yet claim the model is better for people who naturally sign fast.

**Team.** Dr. Smriti Srivastava (Associate Professor, Computer Science and Engineering, R. V. College of Engineering; first and corresponding author), Gauri, Shivansh Shekhar and Surjojoti Som (Electronics and Communication, R. V. College of Engineering).

**Status (8 Dec 2026).** Phase 1 (conference paper) is finished and frozen as a backup. Phase 2 (journal paper for IEEE Access) is about 85 % done; the deadline for presenting is around 18 December 2026.

---

# 2. Background you need (no prior knowledge assumed)

## 2.1 Sign languages and ISL

- A **sign language** is a full natural language, with its own grammar, made with the hands, face, head and body. It is **not** "English with hand gestures". ISL has its own word order and grammar, different from English and from American Sign Language.
- **Indian Sign Language (ISL)** is used by deaf communities across India. Compared with English or ASL, very little technology and data exist for it.
- **Manual** signals = what the hands do (hand shape, position, movement).
- **Non-manual markers** = everything else: eyebrows, eyes, mouth shapes, head movements, body lean. They carry grammar. Examples in ISL:
  - raised eyebrows often mark a **yes/no question** ("Are you going home?");
  - a **head shake** often marks **negation** ("I am *not* going");
  - **mouth shapes** (mouthings) help tell apart signs with similar hand movements.
- So a translator that ignores the face can, in principle, not tell "You are going home." from "Are you going home?" when the hands are the same. This is the starting point of our project.

## 2.2 Recognition vs. translation

| Task | Input | Output | Example |
|---|---|---|---|
| Isolated sign recognition | one clip = one sign | one word | clip → "HOUSE" |
| Continuous recognition | a signed sentence | a list of sign labels (**glosses**) in sign order | → "YOU HOME GO QUESTION" |
| **Translation (our task)** | a signed sentence | a fluent **English** sentence | → "Are you going home?" |

Only translation gives a deaf person a real conversation with a non-signer, so we do translation. A **gloss** is a written label for a sign (like "HOME"); our system does not need glosses, it goes straight from signing to English ("gloss-free").

## 2.3 Keypoints instead of video

- A video frame is millions of pixels. Instead of feeding pixels to the model, we use **keypoints** (also called landmarks or pose): the (x, y, z) positions of important body points, such as wrists, finger joints, lips and eyebrows.
- **MediaPipe Holistic** (free software from Google) finds these points in every frame: 33 body points, 21 points per hand, and 468 face points.
- **Why keypoints and not video?**
  1. **Privacy:** only point positions leave the camera, not the person's face image.
  2. **Speed:** a few hundred numbers per frame instead of millions of pixels, so it runs in real time on a laptop.
  3. **Robustness:** background, lighting and clothing matter less.
  4. **It is what current ISL work uses**, so comparisons are fair.
  5. **The dataset provides it:** iSign already includes MediaPipe keypoints for every clip.
- The price: keypoint models usually score lower than full-video models, and face points are noisy when hands cover the face.

## 2.4 Machine learning basics used in this project

- **Model:** a large mathematical function with millions of adjustable numbers (**parameters**). Ours has about 65 million.
- **Training:** showing the model many examples (signing → correct English sentence) and slowly adjusting the parameters so its outputs get closer to the correct sentences. The measure of "how wrong" is the **loss**.
- **Epoch:** one full pass over all training examples. We train for 20 epochs.
- **Train / validation / test split:** we divide the data into three parts. The model learns from the **training** part; we use the **validation** part to pick the best moment during training (the best "checkpoint"); and we report final results on the **test** part, which the model never saw. Reporting on unseen data is what makes results honest.
- **Seed:** training involves randomness (starting values, data order). The **seed** is the number that fixes this randomness. Training the same model with different seeds gives slightly different results, so serious papers train several seeds. We use seeds 42, 7 and 13.
- **GPU:** a graphics card that makes training much faster. We trained on free GPUs from Kaggle (NVIDIA T4).
- **Encoder / decoder:** our model has two halves. The **encoder** reads the signing and turns it into a numeric summary; the **decoder** writes the English sentence word by word from that summary.
- **Transformer:** the standard neural-network design for sequences (used in ChatGPT, translation systems, etc.). It lets every moment of the signing "look at" every other moment.
- **T5-small:** a pretrained English text model from Google (about 60 million parameters). It already knows English well, so we use it as our decoder and fine-tune it to write sentences from signing.
- **Beam search:** when writing the sentence, the decoder keeps the 4 best partial sentences at each step (beam size 4) instead of only the single best word, which gives better sentences.

## 2.5 How translation quality is measured

| Metric | What it measures | Notes |
|---|---|---|
| **BLEU-4** | How many 1-, 2-, 3- and 4-word sequences of our output also appear in the correct sentence (0–100). | The standard score. Very strict: a correct paraphrase with other words scores badly. All ISL systems score under 10 on iSign. |
| **chrF** | Like BLEU but on characters; forgives small word-form differences. | More stable at low scores. |
| **ROUGE-L** | Longest shared word sequence between output and reference. | Extra check. |
| **BERTScore** | **Meaning** similarity, computed by an AI language model (RoBERTa). Paraphrases still count. | Added in phase 2. We rescale it so 0 ≈ unrelated, 100 = identical. |
| **Question / negation recall** | Of the correct sentences that are questions (or contain "not/no/never"), how many of our outputs are also questions (or negated)? | Our "grammar" check. Labels come from the English text, not from the signing. |
| **Boundary F1** | How well the live system finds the ends of sentences (0–100 %). | For streaming. |
| **Latency, fps** | How long the system takes; frames per second it can process. | For real-time use. |

## 2.6 How we decide a difference is real (statistics)

- A model can look better just by luck (lucky seed, lucky test sentences). Two tools protect us:
  1. **Several seeds** (repeated training runs). A claim only counts if it holds across seeds.
  2. **Paired bootstrap test.** We randomly re-draw the test sentences 1,000 times and check how often model B beats model A. This gives a **p-value**: p < 0.05 means "less than 5 % chance this is luck"; p < 0.001 means "less than 0.1 %". It also gives a **95 % confidence interval (CI)**: the range where the true difference very likely lies.
- **"Mean ± std"** (for example 2.14 ± 0.09) means: average over seeds, plus how much the seeds spread.

---

# 3. The problem and the research gap

## 3.1 How we found the gap

Before building anything, we read about 36 papers on sign language recognition and translation (stored locally in `notes/`, `papers_web/`, `papers_extra/`) and every ISL paper of the WSLP 2026 workshop (the main ISL translation competition). The summary is in `RESEARCH_GAP_ANALYSIS.md`. We looked for something that (a) matters for deaf users, (b) nobody had done for ISL, and (c) we could do with free GPUs in a few weeks.

## 3.2 The three gaps we found

1. **The face is missing.** Every pose-based ISL translator we found keeps 33 body and 42 hand points and drops the face (iSign baselines, Dhamecha et al., ISLiM, Shrestha et al., SignFlow). Face-aware translation has helped Chinese and German sign language (FEA-SLT, 2026), but nobody had tested it on ISL, or asked *which part* of the face helps.
2. **Speed is fixed.** No ISL translation paper tests what happens when people sign faster.
3. **No streaming.** ISL systems translate pre-cut clips. The few real-time systems are closed-domain (a fixed list of phrases) and output glosses (SignFlow) or take 6.5 seconds per answer (ISL-CA).

## 3.3 Why these gaps (and not others)

- **They matter for real users:** a live conversation needs streaming, people sign at different speeds, and ISL grammar lives partly on the face.
- **They are testable** on a public benchmark (iSign) with free compute.
- **They fit together** into one system and one paper.
- Other gaps we considered but left for later: a hand-annotated test set for facial grammar (needs ISL experts), signer-independent testing (iSign has no signer IDs), and running on a phone.

## 3.4 The closest existing work

| System | Input | Face? | Speed test? | Live stream? | Output | Reported iSign BLEU-4 |
|---|---|---|---|---|---|---|
| iSign baseline (2024) | pose | no | no | no | English | 1.47 |
| PoseStitch-SLT (2025) | pose | no | no | no | English | 3.43 |
| Roychowdhury et al. (2025) | full video + motion | implicit | no | no | English | 8.58 (on a 10k-sentence subset) |
| Dhamecha et al. (WSLP 2026) | body + hands | no | no | no | English | (unclear scale) |
| ISLiM (WSLP 2026) | pose | no | no | no | English | 5.85 (easier split, see 8.9) |
| SignFlow (2025) | video + pose | no | no | yes | glosses only | closed vocabulary |
| ISL-CA (2025) | video | no | no | yes (6.5 s) | closed domain | — |
| **FaST-ISL (ours)** | pose | **yes (gated)** | **yes** | **yes** | **English + speech** | 2.40 (strict split), 4.82 (ISLiM split) |

Each paper's BLEU comes from its own data split, so these numbers cannot be compared directly. Section 8.9 explains why.

---

# PART B: WHAT WE BUILT

# 4. The data

## 4.1 iSign

- **iSign** (Joshi et al., ACL Findings 2024) is the largest public ISL→English dataset: 127,237 video clips, each with one English sentence. 126,846 have a non-empty sentence (391 are empty and skipped). Sentences are 10.8 words long on average.
- The clips come from about 6,000 YouTube videos (news, education, stories) signed by interpreters.
- iSign is **for research use only** and is **gated** on Hugging Face: you must accept its terms and use an access token. A real product would need its own consented data.
- Clip IDs look like `videoID-12`: the video ID plus the position of the sentence in that video. This matters for splitting (4.3) and for building continuous streams (5.8).

## 4.2 Converting the data (step 1, done once)

- iSign provides MediaPipe keypoints for every clip, but as a 170 GB archive. That is too big for free cloud disks.
- **Decision:** our conversion notebook (`kaggle/1_convert_isign.ipynb`, code in `colab/isign_pose_convert.py`) **streams** the archive straight from Hugging Face, unzips it on the fly, and keeps only what we need. Nothing large is ever written to disk; if the connection drops, it resumes from the last byte.
- For each clip we keep, per frame: 33 body points (x, y, z, visibility), a **152-point face subset**, and 2 × 21 hand points. That is a 714-number vector per frame, stored as float16 (half precision, to save space).
- Clips are packed into **255 "shards"** (files of many clips each). Later notebooks load these shards as their input (`isign-convert`).
- **The face subset (152 of 468 points):** lips 40, eyes 32, eyebrows 20, face outline 36, nose 24 (listed in `islt/face_regions.json`). Why not all 468? Most mesh points are cheek and forehead points that carry little grammar and would add noise and size. We kept the regions that linguistics says matter (mouth, eyes, brows) plus outline and nose for head pose.
- **Frame rate:** we use **10 frames per second** and at most 256 frames (25.6 s) per clip. Why 10 fps? Signs take a few hundred milliseconds, so 10 fps keeps the movement while making sequences short (faster training, real-time on a laptop).

## 4.3 Splitting the data: by video, not by clip

- **Our split:** we assign whole **videos** to training, validation or test (90 / 5 / 5 %), using a hash of the video ID. Result: 115,577 / 5,944 / 5,325 clips from 5,501 / 282 / 275 videos. A test clip lasts 7.9 s on average.
- **Why by video?** Clips from the same video share the signer, background, camera, topic and often similar sentences. If clips from one video are in both training and test, the model can "recognise the video" instead of really translating, and the score looks better than it is. Splitting by video tests what matters: translating **new** recordings.
- **Consequence:** our scores are lower than papers that split per clip (like ISLiM). We later proved this effect (section 8.9).
- Note: iSign has no signer IDs, so we cannot guarantee that a test signer never appears in training; a video-level split is the strictest split possible with iSign.

---

# 5. The system, step by step

The full pipeline (Figure 1 of the paper):

**Camera → MediaPipe keypoints → five input streams → gated face fusion → multi-rate temporal encoder → Transformer → T5 decoder → English text → speech.**
In parallel, the **boundary detector** watches the keypoints and decides where each sentence ends.

## 5.1 The five input streams (`islt/features.py`)

From each frame's keypoints we build five groups of numbers:

| Stream | Content | Normalisation (and why) |
|---|---|---|
| **body** | 25 upper-body points | Centred on the shoulder midpoint and divided by shoulder width, so it doesn't matter where the person stands or how far from the camera. |
| **hands** | each hand in body coordinates **and** relative to its own wrist | The first tells *where* the hand is; the second tells the hand *shape* (scaled by palm size). |
| **face** | the 152 face points | Relative to the face centre, divided by the eye distance, so it describes the **expression** independent of head position. |
| **head** | 6 numbers: face position and size relative to the shoulders, roll (tilt of the eye line), and yaw/pitch proxies (nose offset) | Describes head movement (nods, shakes) separately from the expression. |
| **present** | 4 on/off flags: body, left hand, right hand, face detected? | Tells the model when a part is missing instead of letting it guess from zeros. |

- If a part is not detected in a frame, its numbers are set to zero and its normaliser is carried over from the last good frame.
- Every stream is fed as **[position, change since last frame]**, so movement is explicit (signs are movements, not poses).

## 5.2 Gated face fusion (the "F" in FaST)

- The **manual** streams (body, hands, present) and the **non-manual** streams (face, head) each go through their own small network, giving two vectors per frame: **m** (manual) and **f** (face).
- A **gate g** (a number between 0 and 1 for each of the 256 channels) decides how much face information passes: **h = m + g × f**. The gate is computed from both m and f, so it can react to what is happening.
- **Why a gate?**
  1. The face is often uninformative (neutral expression) or noisy (hands in front of the face). A gate can close then and open only when the face carries meaning.
  2. It cannot make things worse than "no face" by much, because the manual path m always passes unchanged.
  3. It lets us study *when* the model uses the face (section 8.11).
- **The gate starts mostly closed** (its bias is initialised to −1): at the beginning of training the model relies on the hands, and opens the face only where it helps.
- **Head pose has its own small network** instead of being mixed with the 304 face numbers. In our synthetic test (section 6.6), when head pose shared the face network, its 6 numbers were drowned out and negation (head shake) stayed at chance level. Giving it its own path fixed this.
- **Alternative we tested:** simple concatenation (just glue m and f together). The gate was clearly better (section 8.5).

## 5.3 The speed-robust encoder (the "S" in FaST)

- **Multi-rate convolution:** three filters look at the movement at three time scales at once (neighbouring frames, every 2nd frame, every 4th frame), and their outputs are mixed. A sign made twice as fast still matches a learned pattern at one of the scales. Then the frame rate is halved (to 5 per second) to make the sequence shorter.
- **Transformer:** 4 layers, 256 channels, 4 attention heads. It lets each moment of the sentence use information from all other moments.
- **Speed augmentation:** during training, each clip is, with probability 0.5, sped up or slowed down by a random factor between 0.5× and 2× (by interpolating between frames). The model therefore sees signing at many speeds. Why? Real signers vary in speed, and our baseline lost a quarter of its quality at 2× speed.

## 5.4 The decoder (T5-small)

- A linear layer converts the encoder's output into the "language" of T5, and the pretrained **T5-small** writes the English sentence. Both encoder and T5 are trained together ("end to end"). We followed Dhamecha et al. (WSLP 2026), who showed T5-small works well on iSign.
- **Why T5-small and not a bigger model?** It fits on a free T4 GPU with batch size 32, trains in about 8 hours per model, and runs fast enough on a laptop CPU. We planned to try T5-base but dropped it because of the deadline.
- Decoding: beam search with 4 beams; the same 3 words may not repeat (stops "the the the" loops).

## 5.5 Keeping the decoder honest: word dropout and contrastive loss

- **The problem we hit (run 1, 27 Nov):** our first baseline scored only 0.84 BLEU. Looking at the outputs, the decoder wrote fluent but generic sentences ("Page number 76" for any textbook clip, generic news for news clips). It scored no worse on sped-up clips than on normal ones, which showed it was barely reading the signing: T5 already knows English so well that it guessed from the sentence beginning alone.
- **Fix 1, decoder word dropout (25 %):** during training, a quarter of the words the decoder sees as "previous words" are replaced by an unknown token. It can no longer predict the next word from English habits alone, so it must look at the signing.
- **Fix 2, contrastive loss (weight 0.3):** an extra training goal that pulls the summary of each signing clip close to the T5 summary of its own sentence and away from other sentences in the batch (InfoNCE). This forces the encoder to capture the sentence's content.
- **Result:** the baseline went from 0.84 to 1.80 BLEU-4. Both fixes are used for **every** system, so all comparisons stay fair.

## 5.6 Streaming: the pause rule (baseline)

- The live system receives keypoints at 10 fps. The simple approach: measure how much the hands move. A sentence starts when the hands are up and moving, and ends after 0.6 s of stillness or when the hands drop. Sentences longer than 12 s are cut at the calmest moment.
- **Why it is not enough:** when someone signs twice as fast, a 0.8 s pause becomes 0.4 s and falls below any fixed threshold, so sentences merge into one long segment the translator cannot handle. Fluent signers also often go straight into the next sentence with no pause at all.

## 5.7 Streaming: the learned boundary detector (the "T" in FaST)

- A small separate network (0.4 million parameters, `islt/boundary.py`) reads the body, hand, head-pose and presence streams frame by frame and outputs the probability that a sentence just ended.
- It is **causal** (uses only the past) except for a **0.3-second look-ahead**: it decides about a frame 3 frames late, so it can see the start of the next sentence. That costs 0.3 s of delay but makes decisions much more reliable.
- **How we train it without labelled streams:** iSign has no continuous recordings with marked boundaries, but clips from the same video are consecutive sentences. So we **stitch** 2–5 consecutive clips of a video into one stream, replay it at a random speed (0.5–2×), and insert a random pause (0–1.2 s, or **no pause** 35 % of the time). We know exactly where each sentence ends, so the detector learns to find boundaries from the movement itself, not only from pauses.
- At run time a boundary is declared at a local peak above 0.5 (and not within 0.6 s of the previous one). Still frames at both ends of a segment are trimmed so pauses are not translated.

## 5.8 The demo (`app/`, `demo/`)

- A small web app (FastAPI server + browser page). The browser sends webcam frames; the server runs MediaPipe, the boundary detector and the translator, shows the keypoints, and displays and speaks each finished sentence. Video files can also be uploaded.
- Everything can run locally on a laptop: only keypoints go to the model, which helps privacy.

---

# 6. The experiments

## 6.1 The systems we compared

Each system changes **one thing** compared with the one before, so we can tell what causes what.

| Name | What it is | Why it exists |
|---|---|---|
| **B0** (body + hands) | Body and hands only, simple encoder, no speed augmentation | The setting of current ISL work: our baseline |
| **B1** | B0 + multi-rate encoder + speed augmentation | Isolates the speed parts without the face |
| **F-mouth / F-eyes / F-eyebrows / F-head** | B1 + one facial region | Which face region helps? |
| **FaST** (full face) | B1 + all face regions + head pose, gated | Our original full model |
| **FaST-concat** | Like FaST but with concatenation instead of the gate | Is the gate necessary? |
| **FaST w/o aug** | FaST without speed augmentation | Is speed augmentation necessary? |
| **F-mouth+brows** | B1 + mouth + eyebrows | Combining the two best regions |
| **F-MBH (final model)** | B1 + mouth + eyebrows + head pose, gated | Best combination; our final configuration |
| **ISLIM_B0 / ISLIM_FMBH** | B0 and F-MBH trained on ISLiM's split | Fair comparison with ISLiM (section 8.9) |

The settings for each system are small files in `configs/ablations/` (for example `F_mouth_brows_head.yaml`); everything else comes from `configs/isign_base.yaml`.

## 6.2 Training settings (same for all)

AdamW optimiser (learning rate 0.0003 for the encoder, 0.0001 for T5, weight decay 0.01), 1,000 warm-up steps then cosine decay, batch size 32, label smoothing 0.1, 20 epochs, keep the checkpoint with the best validation BLEU-4. One model takes about 23–25 minutes per epoch on one T4, so about 8 hours; two models train side by side on Kaggle's 2× T4 machine.

## 6.3 Tests we run on every model

- **Normal test:** the 5,325 test clips at normal speed.
- **Speed test:** the same clips replayed **1.5×** and **2×** faster (by dropping frames). Why? To measure robustness to fast signing, which no ISL paper had done.
- **Non-manual test:** question and negation recall, using labels derived from the English sentence ("?" at the end = question; "not/no/never/n't…" = negation). Why? BLEU cannot tell whether "not" was kept, and a hand-annotated test set needs ISL experts.
- **Streaming test:** we stitch 5 consecutive test sentences of a video into one stream with 0.8 s, 0.4 s or **no** pauses, replay it at 1×, 1.5× and 2×, and measure boundary F1, stream BLEU and latency, for the pause rule and the learned detector (200 streams per setting).
- **Laptop speed test** (`islt/bench.py`): MediaPipe, detector and translator timed on an Apple M3 CPU with a 40 s webcam recording.

## 6.4 Repeated training runs (seeds)

- In early December we found that one extra baseline run scored 2.35 instead of 1.80, a bigger difference than many of our gains. So for the three main systems (B0, FaST, F-MBH) we trained **three seeds each** (42, 7, 13) and compare **every face run with every baseline run** (3 × 3 = 9 pairs per face model, 18 in total).
- A claim is "seed-robust" only if it holds in all pairs.

## 6.5 Extra analyses added in phase 2

- **Natural signing speed** (`islt/natural_speed.py`): we measured how fast each real test clip is signed (seconds per word, wrist speed), split the clips into slow / middle / fast thirds, and compared models inside each third. Why? Our 2× test is artificial; a reviewer would ask about real fast signers.
- **ISLiM comparison** (`islt/islim_split.py`): we studied ISLiM's released data split, re-implemented their text cleaning, re-scored our outputs their way, and trained our models on their exact split.
- **Meaning score** (`islt/semantic.py`): BERTScore on all main runs. Why? At low BLEU, reviewers ask whether meaning improves or only wording.
- **Gate analysis** (`islt/gate_analysis.py`): we recorded the gate values on all test clips for 9 gated models to see when the face is used.

## 6.6 Synthetic sanity check (before using real data)

- Before spending GPU time on iSign, we built a **toy sign language** (`islt/synthetic.py`): 20 "words", each a distinct right-hand path and shape; 30 % of sentences are questions marked **only** by raised eyebrows, and 30 % are negations marked **only** by a head shake.
- **Why?** If our code works, only face-aware models can get questions and negation right, and only speed-augmented models can handle 2× speed. This tests the implementation before testing ISL.
- Result: body+hands got questions/negation at chance level (65–69 %), the face-aware models got 100 %; speed augmentation raised 2× BLEU from 16 to 54, and the full system kept 83 BLEU at 2×. The learned boundary detector found every boundary in all six streaming settings. So the code does what it should. These numbers test the code, not ISL.

---

# 7. How the work was actually done

## 7.1 Where things run

- **The laptop (Apple M3)** writes code, runs tests, analyses results, builds the paper and runs the demo.
- **Kaggle** (free, about 30 GPU hours per account per week, 2× NVIDIA T4) does all training. Notebooks clone our code from GitHub, read the converted data (`isign-convert` notebook output), train, and save results. Each session can last about 12 hours, so our notebook stops cleanly at 11 hours, and training **resumes** from the last epoch in the next session.
- **GitHub** (`sengarshivansh/ISL`) stores the code. Some folders stay local only (notes, demo models, process files, presentations, ISLiM's data file, IEEE's template files).

## 7.2 The training runs (timeline)

| Run | When | Account | What was trained / done |
|---|---|---|---|
| 1 | 27 Nov | Shivansh | First baseline (0.84 BLEU: decoder collapse, fixed in run 2) |
| 2 | 28 Nov | Shivansh | B0 1.80, FaST 2.07 (after word dropout + contrastive loss) |
| 3 | 29 Nov | Shivansh | B1, FaST w/o aug |
| 4 | 29 Nov | Shivansh | FaST-concat, F-eyebrows |
| 5 | 5 Dec | Gauri | F-mouth, F-head, F-eyes |
| 6 | 5 Dec | Gauri | F-mouth+brows, **F-MBH (final model)** |
| 7 | 5–6 Dec | Gauri | Second seeds (B0, FaST), boundary detector, streaming tests |
| 8 | 6 Dec | Gauri | Second seed F-MBH, third seed B0, more streaming tests |
| 9 | 6 Dec | Gauri (CPU) | Gate analysis for 9 models (GPU queue was stuck, ran on CPU) |
| 10 | 8 Dec | Shivansh | Third seeds of FaST and F-MBH, clip statistics |
| 11 | 8 Dec | Shivansh | B0 and F-MBH on ISLiM's split |
| 12 | 8–9 Dec | Shivansh | Second seeds (seed 7) on ISLiM's split: B0 4.18, F-MBH 4.75 |

- **Sequential runs only:** we decided to run one Kaggle account at a time, not several in parallel, to keep things simple and avoid duplicate work.
- **When the GPU queue was stuck,** we waited, tried another account, or switched to CPU for light jobs. We discussed Colab (about Rs 1,000 per 100 compute units) and other platforms as backups but did not need them.

## 7.3 Process tracking

- `process/STATUS.md` (current state) and `process/LOG.md` (history) are updated after every step, so that work can continue with a different AI assistant (Claude or ChatGPT) or a different teammate without losing context. `AGENTS.md` holds the working rules.
- Every paper change is also explained in the plain-language **explanation PDFs** (one for phase 1, one for phase 2).

---

# PART C: WHAT WE FOUND

# 8. Results

## 8.1 All models on our split (one seed each, seed 42)

BLEU-4 on 5,325 test clips; "2×" = clips replayed twice as fast.

| System | Normal | 1.5× | 2× |
|---|---|---|---|
| B0 body + hands | 1.80 | 1.81 | 1.53 |
| B1 + speed aug, multi-rate | 1.91 | 1.78 | 1.66 |
| + mouth | 2.43 | 2.37 | 2.26 |
| + eyes | 2.11 | 2.03 | 1.97 |
| + eyebrows | 2.44 | 2.39 | 2.17 |
| + head pose | 2.28 | 2.18 | 2.06 |
| + mouth + eyebrows | 2.05 | 2.01 | 1.78 |
| **+ mouth + eyebrows + head (F-MBH, final)** | **2.40** | **2.38** | **2.17** |
| Full face, gated (FaST) | 2.07 | 2.09 | 1.96 |
| Full face, concatenation | 1.64 | 1.70 | 1.70 |
| Full face, gated, no speed aug | 2.21 | 2.09 | 1.69 |

All systems beat the original iSign pose baseline (1.47), but all are low in absolute terms, like every pose-based iSign system.

## 8.2 The main result across seeds (the most important table)

| Model (3 seeds) | BLEU-4 normal | BLEU-4 2× | Drop at 2× | Negation recall | Meaning (BERTScore) 2× |
|---|---|---|---|---|---|
| B0 body + hands | 2.07 ± 0.27 | 1.55 ± 0.02 | 24 % | 42–47 % | 26.46 ± 0.33 |
| FaST full face | 2.09 ± 0.04 | 1.95 ± 0.05 | 7 % | 51–55 % | 26.91 ± 0.16 |
| **F-MBH (final)** | 2.28 ± 0.16 | **2.14 ± 0.09** | **6 %** | **56–57 %** | **27.59 ± 0.43** |

**What holds in every comparison (seed-robust):**

1. **Fast signing (2×):** all 18 face-run vs. baseline-run pairs favour the face model (+0.32 to +0.67 BLEU-4, all p < 0.001). The baseline loses a quarter of its score at 2×, the face models 6–7 %.
2. **Negation:** every face run keeps more negations than every baseline run (51–57 % vs. 42–47 %).
3. **Streaming:** with the same learned segmentation, the face models also lead on continuous signing at 2× (stream BLEU-4 3.35 and 3.58 vs. 2.75).
4. **Meaning:** at 2×, F-MBH beats every baseline run on BERTScore (9 of 9 pairs); at normal speed it is ahead in 8 of 9.

**What does NOT hold (and we say so):**

- **Normal-speed BLEU:** baseline seeds range from 1.80 to 2.35. Of 18 pairs, 8 favour the face, 6 tie, 4 favour the baseline. F-MBH is ahead on average (+0.21), but not against every baseline run, so we make **no** normal-speed BLEU claim.
- **Question recall:** one baseline seed reaches 35 %, the same as the face models, so it is not a claim.

**Why this matters:** in phase 1 we first wrote "+15 % BLEU". More seeds showed that number was partly luck. We rewrote the paper to lead only with what survives all seeds. This is the most defensible part of the paper.

## 8.3 Which part of the face matters

- Every single region beats "no face" (B1) at both speeds (p < 0.01).
- **Mouth and eyebrows help most** (2.43 and 2.44), then head pose (2.28), then eyes (2.11).
- The **full face** (all 152 points) is *worse* on BLEU than mouth or eyebrows alone, but best for grammar (question recall 35 %, negation 55 %). Likely reason: the many extra points add noise that hurts content words.
- **Mouth + eyebrows + head (F-MBH)** gets both: high BLEU (2.40) and the best grammar (questions 36 %, negation 56 %). So it became our **final model**.
- Mouth + eyebrows *without* head pose scored only 2.05, which is odd because each part alone scores 2.4. Its validation curve stayed low from the start, which points to an unlucky run, so we treat single-run differences below about 0.3 BLEU with caution.
- This matches ISL linguistics: mouthings separate similar signs, eyebrows mark questions, head shakes mark negation. It also matches Pham & Avramidis (2025), who found the mouth most useful for isolated signs.

## 8.4 Speed: augmentation and face work only together

- Speed augmentation alone barely helps at 2× (B1 keeps 87 %, B0 85 %).
- The face alone makes speed robustness **worse** (FaST w/o aug falls from 2.21 to 1.69, keeping only 76 %).
- **Only the combination** keeps 95 %.
- Likely reason: facial movements are short events (a quick brow raise) that disappear when frames are dropped, unless the model has seen sped-up faces during training.
- Speed augmentation is a **trade-off**: without it, normal-speed BLEU is slightly higher (+0.14), but at 2× the augmented model is clearly better (+0.27, p = 0.001). We keep it because live signing is often fast.

## 8.5 Gate vs. concatenation

With the same inputs, the gated model scores 2.07 vs. 1.64 for concatenation at normal speed (+0.42, p < 0.001) and 1.96 vs. 1.70 at 2×. So the gate is clearly better than simply gluing the face to the hands. (One seed; the gap is larger than typical seed noise.)

## 8.6 Naturally fast signing (an honest negative result)

- Our 2× test drops frames evenly, which is not how people sign fast. So we measured the **natural** signing rate of each test clip and split clips into slow (median 1.15 s per word), middle and fast (0.44 s per word) thirds.
- F-MBH beats the baseline in **all three** groups on chrF (+0.30, +0.47, +0.41).
- **But** the gain in the fast group is **not larger** than in the slow group (difference +0.09 BLEU-4, 95 % CI [−0.13, 0.32], not significant). Measuring by wrist speed gives the same answer.
- **Conclusion:** the big 2× advantage shows robustness to **dropped frames**. Whether the face helps more for **genuinely fast signers** is not proven; iSign has no recordings of the same sentence at different speeds. We narrowed our claim accordingly, in the abstract and the limitations.

## 8.7 Meaning-based score (BERTScore)

- On our split: F-MBH 28.18 ± 0.54 (normal) and 27.59 ± 0.43 (2×) vs. B0 27.28 ± 0.93 and 26.46 ± 0.33. F-MBH beats every baseline run at 2× (9/9) and 8/9 at normal speed. FaST is only slightly ahead.
- In meaning terms, all models lose only 2–3 % at 2× (BLEU loses 6–24 %). So at high speed the models mostly lose **exact wording**, not content.
- We did **not** use COMET, another popular metric, because it needs the source sentence as text, and our source is a sign video.

## 8.8 Grammar examples

Counting sentences where all runs agree: in 17 of the 530 negated test sentences, all three F-MBH runs keep the negation and all three baseline runs lose it; only 3 go the other way. Example from the paper:

- Reference: "If you **don't** have a juicer, you can put these pieces in a blender"
- Baseline: "I'm going to tell you how to make a smoothie for you"
- F-MBH: "If you **don't** have a blender, then you'll be able to use it for a long time"

The face model often gets the polarity and sentence frame right while content words are still wrong. That matches the low BLEU of all pose-based iSign systems, and we show such an example on purpose.

## 8.9 The ISLiM comparison (why their 5.85 is not comparable to our 2.4)

ISLiM (WSLP 2026) reports 5.85 BLEU-4 and released its data split. We checked it:

1. **Their test overlaps their training:** 98.2 % of their 6,304 test clips come from a video that also has clips in their training set (ours: 0 %).
2. **Their reference sentences are simplified before scoring:** lower case, no punctuation, numbers split into digits, rare words replaced by "unknown", and capitalised words inside a sentence replaced by "person" (4.9 % of all test words become "person").
3. **Scoring our existing outputs their way** (no retraining) raises F-MBH from 2.40 to 3.36 and B0 from 1.80 to 2.56: about +0.8 BLEU from the scoring alone.
4. **Training our models on exactly their split and text (runs 11 and 12, two seeds each; mean ± std):**

| | Normal | 2× | Drop | BERTScore normal |
|---|---|---|---|---|
| ISLiM (their paper) | 5.85 | — | — | — |
| Our baseline B0 | 4.11 ± 0.10 | 2.93 ± 0.10 | 29 % | 16.40 |
| **Our F-MBH** | **4.82 ± 0.09** | **4.07 ± 0.10** | **16 %** | **18.58** |

- So **most of the gap to ISLiM comes from how they test**. About 1 point remains, possibly from their larger encoder and 10× longer training (200 vs. our 20 epochs; our validation score had nearly levelled off).
- On this split the face helps **much more**, and in every run pairing: across the 4 face-vs-baseline seed pairs, +0.57 to +0.84 BLEU-4 at normal speed and +0.99 to +1.29 at 2× (all 8 tests p < 0.001); BERTScore +1.6 to +2.8 (also 8/8). A likely reason: with test signers also seen in training, signer-specific facial cues become useful. Their split measures in-domain performance; ours measures new recordings.
- Both models write "person" about twice as often as the references do (8.6–9.3 % vs. 4.9 %), a cheap way to score on simplified text.
- We do **not** claim to beat ISLiM. We claim a fair, measured comparison.
- We re-implemented their text cleaning ourselves (it reproduces 99.8 % of their references) instead of running their downloaded script.

## 8.10 Streaming and latency

- **Pause rule:** boundary F1 63 % at normal speed with 0.8 s pauses, but 32–37 % with no pauses and 40–58 % at higher speed.
- **Learned detector:** 85–92 % F1 whenever there are pauses, at every speed, and 65–74 % with no pauses. Stream BLEU-4 rises accordingly (3.58 vs. 2.08 at 2× with 0.8 s pauses).
- **Laptop (Apple M3 CPU, no GPU):** MediaPipe 20.4 ms per frame, boundary detector 0.6 ms → up to **47 frames per second**, far above the 10 fps the model needs. Translating a finished sentence takes 180–241 ms (3–8 s sentences). So the text appears about 0.3 s (look-ahead) + 0.25 s after a sentence ends.

## 8.11 What the gate does

- The gate is neither closed nor fully open: mean 0.29–0.33; only 27–54 of 256 channels are open on average.
- On **question** sentences the gate is slightly higher in all 9 models (+0.006 to +0.019; significant in 8 of 9).
- On **negated** sentences the average gate is slightly *lower*, but 19–43 channels open *more* while others close: negation changes **which** face channels pass rather than how much.
- Over time, in models that include face outline and nose points, the gate tends to close when the face and head move a lot (correlation −0.23 to −0.41), perhaps filtering noisy frames; this is a hypothesis we word carefully.

---

# 9. Strengths and weaknesses

**Strengths**

1. A clear, checked research gap (face, speed, streaming), with all three addressed in one working system.
2. Main claims tested with three training runs per model and significance tests.
3. Honest reporting: failed claims (normal-speed BLEU, question recall, natural fast signing) are stated, not hidden.
4. Clean ablations: each system changes one thing.
5. Two different data splits (ours and ISLiM's) and a meaning-based score.
6. A fair, measured explanation of the gap to the best published system.
7. Real-time on a laptop CPU, with a working demo.

**Weaknesses (and our answer)**

1. **Low absolute BLEU** (2.4 on our strict split, 4.82 on ISLiM's): true for all pose-based iSign work; we don't claim state of the art; the ISLiM analysis shows most of the gap is the test setup.
2. **Still about 1 BLEU below ISLiM on their split:** possibly bigger encoder and much longer training; stated honestly.
3. **One dataset** (iSign, mostly news/education, interpreters): a second dataset is future work.
4. **Artificial speed test:** narrowed claim; a set of real fast signers (e.g., recorded with an ISL teacher) is future work.
5. **Automatic grammar labels** from English text, not from the signing; a hand-annotated subset is future work.
6. **Fewer seeds** for the single-region ablations (one) and the ISLiM split (two instead of three).
7. **No Deaf user study yet.**

---

# PART D: THE PAPER, DECISIONS AND NEXT STEPS

# 10. The paper

## 10.1 Phase 1 (conference version) — finished and frozen

- An IEEE conference-style paper in the format of the group's earlier RVCE paper (4 authors, "Abstract:/Index Terms:" style), with 4 figures and the seed results available at the time (2 seeds for the face models).
- **Frozen on 7 Dec 2026** in `paper/phase1_backup/` (PDFs + exact sources) and the git tag `phase1-conference`. It is never edited again. If phase 2 is not ready by the deadline, phase 1 is presented.

## 10.2 Phase 2 (journal version, target IEEE Access) — about 85 % done

Added in phase 2:

- third seeds for all main models (18 comparisons instead of 12);
- the natural signing-speed analysis (honest negative result);
- the ISLiM comparison (split analysis, re-scoring, training on their split);
- BERTScore meaning scores;
- a related-systems comparison table, a Discussion section and an "evaluation study" contribution;
- a corrected clip count (126,846 with a sentence);
- the official **IEEE Access template** (10 pages): 150–250-word abstract without abbreviations, alphabetical keywords, author biographies.

Files: `paper/phase2/paper_phase2_access.pdf` (main), built with `paper/phase2/build_access.sh`; plain-language explanation in `paper/phase2/explanation/pdf/paper_explanation_phase2.pdf`.

## 10.3 Why IEEE Access

It is a respected, fast, broad IEEE journal that accepts applied systems papers with honest, well-tested results. Higher journals (IEEE Transactions) would want stronger absolute results or more datasets; we plan for those later. **Note:** IEEE Access charges an article processing fee (around US$2,000, check the current amount) if accepted; the team and Dr. Smriti must decide before submitting.

## 10.4 Still to do

1. DONE (9 Dec): run 12 added.
2. Team details: funding line and author biographies (red TODOs in the PDF).
3. Full proofread, cover letter, team review.
4. Decide on the publication fee.
5. Optional: ISL teacher check of about 100 translations (is the meaning right? is the negation/question right?).

# 11. The important decisions, and why

| Decision | Why | Alternative we rejected |
|---|---|---|
| Translate to English (not glosses) | Only full English helps a real conversation | Gloss recognition (SignFlow) |
| Use keypoints, not video | Privacy, real-time on a laptop, matches iSign and current ISL work | Video models: heavier, need big GPUs |
| iSign dataset | Largest public ISL→English dataset, has keypoints | Small self-recorded sets |
| 152-point face subset | Keeps grammar regions, drops noisy mesh points | All 468 points (noise, size) |
| 10 fps, ≤ 256 frames | Enough for sign movement; short, fast sequences | 25–30 fps (slower, little gain) |
| Split by video | Tests new recordings; no leakage | Per-clip split (inflates scores, proven in 8.9) |
| Gated fusion, gate starts closed | Face often noisy; gate can close; lets us analyse it | Concatenation (tested: worse) |
| Separate head-pose path | 6 head numbers were drowned by 304 face numbers (synthetic test) | Head pose inside the face stream |
| Multi-rate encoder + speed augmentation | Real signers vary in speed | Fixed-speed training (baseline loses 24 % at 2×) |
| T5-small decoder | Pretrained English, fits a free T4, fast on CPU | T5-base (dropped for time) |
| Word dropout + contrastive loss | Decoder ignored the signing in run 1 (0.84 BLEU) | No fix (decoder collapse) |
| Learned boundary detector, 0.3 s look-ahead | Pause rule fails on fast / pause-free signing | Pause rule only |
| Train detector on stitched clips | No labelled continuous ISL streams exist | Manual labelling (no time, no experts) |
| Synthetic test language first | Proves the code works before spending GPU hours | Debugging directly on iSign |
| Three seeds, paired bootstrap | One run can be luck (B0 varied 1.80–2.35) | Single runs (misleading +15 % claim) |
| Lead with seed-robust claims only | Honest, protects against reviewers rerunning the code | Headline "+15 % BLEU" |
| F-MBH as final model | Best mix of BLEU and grammar, most robust at 2× | Full face (worse BLEU) |
| BERTScore, not COMET | COMET needs a text source; ours is video | COMET |
| Own re-implementation of ISLiM's cleaning | Safe and checkable (99.8 % match) | Running their downloaded script |
| Freeze phase 1 before phase 2 | Always have a complete paper for the deadline | One evolving paper |
| IEEE Access for phase 2 | Realistic, respected, accepts honest applied work | Transactions (later) |
| Sequential Kaggle runs | Simple, no duplicate work | Several accounts in parallel |

# 12. Questions reviewers (or teachers) may ask, with answers

- **"Why is BLEU so low?"** All pose-based iSign systems are low (original baseline 1.47). We use a strict video-level split; on ISLiM's easier split we reach 4.82. We compare against a matched baseline and do not claim state of the art.
- **"Is the face gain real or luck?"** At 2× it holds in all 18 seed pairs (p < 0.001) and in meaning (9/9). At normal speed it is not reliable on our split, and we say so. On ISLiM's split it is large and holds in all 4 seed pairs (+0.57 to +0.84, all p < 0.001).
- **"2× speed is artificial."** Yes. We tested natural signing rates: the face helps for slow and fast signers alike, but not more for fast ones. The paper says the result is robustness to frame dropping.
- **"Your grammar labels are automatic."** Yes, from English punctuation and negation words. That is a proxy; an expert-annotated subset is future work.
- **"Why not use video?"** Privacy, real-time on a laptop, and comparability with ISL pose-based work.
- **"Why is ISLiM still higher on its own split?"** Possibly a larger encoder and 10× longer training. We report it honestly.
- **"Can it be used by deaf people today?"** Not for anything important. It is a research prototype; translations often have the right sentence type but wrong content words.
- **"Is the data allowed for a product?"** No. iSign is research-only; a product needs consented data.

# 13. What could come next (future work)

Longer training and a larger decoder; a second dataset (e.g., How2Sign for ASL); a hand-annotated non-manual test set with ISL interpreters; recordings of real fast signing; a study with Deaf users; running on a phone; and the official WSLP test (its references are currently hidden).

---

# PART E: REFERENCE

# 14. Map of the code and folders

| Path | What it is |
|---|---|
| `islt/features.py` | Keypoint layout, the five streams, normalisation, face regions, speed resampling |
| `islt/data.py` | Loading iSign shards, the video-level split, augmentation, batching, question/negation tags |
| `islt/model.py` | The FaST-ISL model: streams → gate → multi-rate conv → Transformer → T5 |
| `islt/train.py` | Training and evaluation (`python -m islt.train --config ...`); resumes from `last.pt` |
| `islt/metrics.py` | BLEU-4, chrF, ROUGE-L, question/negation accuracy and recall |
| `islt/significance.py` | Paired bootstrap tests |
| `islt/stream.py` | Pause-rule segmenter and live translator |
| `islt/boundary.py` | Learned sentence-boundary detector |
| `islt/eval_stream.py` | Streaming evaluation (boundary F1, stream BLEU, latency) |
| `islt/holistic.py` | Live MediaPipe → model input |
| `islt/bench.py` | Laptop speed test |
| `islt/gate_analysis.py` | When does the gate open? |
| `islt/clip_stats.py`, `islt/natural_speed.py` | Natural signing-rate analysis |
| `islt/islim_split.py` | ISLiM split and text normalisation |
| `islt/semantic.py` | BERTScore |
| `islt/synthetic.py` | Toy sign language for testing |
| `islt/report.py`, `islt/figures.py` | Result tables and paper figures |
| `configs/` | Settings: `isign_base.yaml` (shared) and `ablations/*.yaml` (one per system) |
| `kaggle/` | `1_convert_isign.ipynb` (data, once) and `2_train_fastisl.ipynb` (training) |
| `colab/` | The same steps for Google Colab |
| `app/` | Demo website (FastAPI server + browser page) |
| `tests/` | Automatic tests (`python -m pytest`; 21 pass) |
| `runs/runs_v2/` | All results, predictions and statistics (local only) |
| `paper/phase1_backup/` | Frozen phase 1 paper (never edit) |
| `paper/phase2/` | Phase 2 journal paper and its explanation |
| `process/` | STATUS and LOG, for handing work over |
| `RESEARCH_GAP_ANALYSIS.md`, `ROADMAP.md` | Literature review and plan |

**Running things (on the Mac):**

- Tests: `.venv/bin/python -m pytest`
- Demo: `.venv/bin/python -m app.server`, then open http://localhost:8000 (with a trained model: set `ISL_CHECKPOINT` and `ISL_BOUNDARY` to the `best.pt` / `boundary.pt` files)
- Paper (IEEE Access): `paper/phase2/build_access.sh`

# 15. Glossary

| Word | Meaning |
|---|---|
| Ablation | An experiment that removes or changes one part to see how much it matters |
| Augmentation | Changing training examples (here: speed) so the model sees more variety |
| Baseline | The simple system we compare against (B0: body + hands) |
| Beam search | Keeping several candidate sentences while decoding, to find a better one |
| BERTScore | Meaning-similarity score computed by an AI language model |
| BLEU-4 | Word-overlap translation score (0–100) |
| Bootstrap test | Re-drawing the test set many times to check if a difference is luck |
| Boundary F1 | How accurately sentence ends are found in a stream |
| Checkpoint (`best.pt`) | Saved model parameters |
| chrF | Character-level translation score |
| Confidence interval (CI) | Range where the true difference very likely lies |
| Contrastive loss (InfoNCE) | Training goal that pulls matching signing and sentence summaries together |
| Decoder / encoder | The part that writes the sentence / the part that reads the signing |
| Epoch | One pass over all training data |
| F-MBH | Our final model: mouth + eyebrows + head pose, gated |
| Gate | Learned valve (0–1) deciding how much face information passes |
| Gloss | Written label for a sign, in sign order |
| GPU | Graphics card used to speed up training |
| iSign | The public ISL→English dataset we use |
| ISLiM | The strongest published pose-based iSign system (5.85 BLEU on its own split) |
| Keypoints / landmarks / pose | Positions of body, hand and face points per frame |
| Latency | Delay between the end of a sentence and its translation |
| MediaPipe Holistic | Google software that finds body, hand and face keypoints |
| Multi-rate convolution | Looking at movement at several time scales at once |
| Non-manual markers | Grammar expressed by face, head and body (not hands) |
| p-value | Chance that a difference is just luck (smaller = more certain) |
| Recall (question/negation) | Share of question/negated references whose output is also a question/negated |
| Seed | Number fixing the randomness of a training run |
| Shard | One of 255 files holding the converted keypoint clips |
| Split (per video / per clip) | How data is divided into train/validation/test |
| Streaming | Translating a continuous live stream instead of pre-cut clips |
| T5-small | Pretrained English text model used as our decoder |
| Transformer | Standard neural network for sequences |
| Validation set | Data used to choose the best checkpoint (not for final results) |
| Word dropout | Hiding some previous words from the decoder during training |
| WSLP | Workshop on Sign Language Processing (ISL translation shared tasks) |
