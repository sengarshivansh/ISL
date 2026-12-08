"""
ISLiM comparison: their released per-clip iSign split and their text normalisation.

ISLiM (github.com/ahmedshoaib/ISLiM, data/splits/isign_all_pose_stitch.csv) reports 5.85 BLEU-4
on a random 90/5/5 per-clip split whose reference text is normalised: lower case, contractions
expanded, punctuation removed, numbers split into digits, words with corpus frequency < 3 ->
"unknown", and capitalised non-initial words -> "person". BLEU is sacrebleu (13a) on lower-cased
text. This module re-implements that normalisation (our own code, written from their description
and script) so our outputs can be scored the same way, and builds that split for training.

    # how much the normalisation alone changes our existing scores (no GPU)
    python -m islt.islim_split rescore --csv isign_all_pose_stitch.csv runs/runs_v2/B0_body_hands ...

    # split statistics: leakage between their train and test
    python -m islt.islim_split stats --csv isign_all_pose_stitch.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "cannot",
    "couldn't": "could not", "won't": "will not", "wouldn't": "would not", "shouldn't": "should not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not", "it's": "it is",
    "that's": "that is", "he's": "he is", "she's": "she is", "i'm": "i am", "you're": "you are",
    "we're": "we are", "they're": "they are", "i've": "i have", "you've": "you have",
    "we've": "we have", "they've": "they have", "let's": "let us", "ain't": "am not",
    "mightn't": "might not", "mustn't": "must not", "needn't": "need not", "shan't": "shall not",
    "there's": "there is", "here's": "here is", "who's": "who is", "what's": "what is",
    "where's": "where is", "when's": "when is", "why's": "why is", "how's": "how is",
}
STOPWORDS = set("""a an the and or but in on at to for of with by from up about into through during
before after above below between out off over under again further then once here there when where
why how all both each few more most other some such no nor not only own same so than too very s t
will just don should now is was are were been be have has had do does did can could would may might
must shall""".split())


def basic_norm(text: str) -> str:
    """Lower case, expand contractions, punctuation -> space, split digits, collapse spaces."""
    words = [CONTRACTIONS.get(w, w) for w in text.strip().lower().split()]
    t = re.sub(r"[^\w\s]", " ", " ".join(words))
    t = re.sub(r"\d+", lambda m: " ".join(m.group(0)), t)
    return re.sub(r"\s+", " ", t).strip()


def _is_name(word: str, pos: int) -> bool:
    return (len(word) > 2 and pos > 0 and word[0].isupper() and word[1:].islower()
            and word.lower() not in STOPWORDS)


class Normaliser:
    """Full ISLiM normalisation; the frequency table comes from their released corpus."""

    def __init__(self, corpus_texts):
        self.freq = Counter(w for t in corpus_texts for w in basic_norm(str(t)).split())

    def __call__(self, text: str) -> str:
        p = [w if self.freq[w] >= 3 else "unknown" for w in basic_norm(text).split()]
        o = text.split()
        if len(o) == len(p):
            p = ["person" if _is_name(ow, i) else pw for i, (ow, pw) in enumerate(zip(o, p))]
        return " ".join(p)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_splits(path, text_col="text"):
    """{'train'|'val'|'test': [(uid, text)]} from the ISLiM csv (text_col: 'text' = normalised,
    'text_original' = raw iSign sentence)."""
    out = {"train": [], "val": [], "test": []}
    for r in read_csv(path):
        out[r["split"]].append((r["uid"], r[text_col]))
    return out


def stats(path):
    from .data import source_video
    rows = read_csv(path)
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    train_videos = {source_video(r["uid"]) for r in by["train"]}
    train_text = {r["text"] for r in by["train"]}
    test = by["test"]
    toks = " ".join(r["text"] for r in test).split()
    return {
        "n": {s: len(v) for s, v in by.items()},
        "test_clips_whose_video_is_in_train_pct": round(100 * sum(source_video(r["uid"]) in train_videos for r in test) / len(test), 1),
        "test_refs_identical_to_a_train_ref_pct": round(100 * sum(r["text"] in train_text for r in test) / len(test), 1),
        "test_tokens": len(toks),
        "person_token_pct": round(100 * toks.count("person") / len(toks), 1),
        "unknown_token_pct": round(100 * toks.count("unknown") / len(toks), 1),
    }


def rescore(path, run_dirs, speed="1.0"):
    """Score existing predictions (our split) with raw, lower-cased and ISLiM-normalised text.
    References for the normalised score are ISLiM's own normalised references (same uid)."""
    import sacrebleu
    from .significance import read
    rows = read_csv(path)
    norm = Normaliser(r["text_original"] for r in rows)
    ref_norm = {r["uid"]: r["text"] for r in rows}
    bleu = lambda h, r: round(sacrebleu.corpus_bleu(h, [r]).score, 2)  # noqa: E731
    out = {}
    for d in run_dirs:
        p = read(Path(d) / f"predictions_speed{speed}.tsv")
        u = [k for k in p if k in ref_norm]
        out[Path(d).name] = {
            "n": len(u),
            "bleu4_raw": bleu([p[k][1] for k in u], [p[k][0] for k in u]),
            "bleu4_lowercased": bleu([p[k][1].lower() for k in u], [p[k][0].lower() for k in u]),
            "bleu4_islim_normalised": bleu([norm(p[k][1]) for k in u], [ref_norm[k] for k in u]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats", "rescore"])
    ap.add_argument("--csv", required=True, help="ISLiM isign_all_pose_stitch.csv")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = stats(a.csv) if a.cmd == "stats" else rescore(a.csv, a.runs)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
