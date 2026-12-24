"""Session 2 fixes: prompt-only loss mask, time-based anneal, code-span flag pattern (2026-12-15)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for sub in ("training/v8", "model/v8", "tokenizer/v8", "training/ph"):
    sys.path.insert(0, str(ROOT / sub))
import codespan  # noqa: E402
import train_v8  # noqa: E402

U, A, E, EOS = 8, 9, 10, 3


def test_prompt_mask_masks_user_through_assistant():
    t = np.array([U, 50, 51, A, 60, 61, E, EOS, 70, 71])
    m = train_v8.prompt_mask(t, U, A)
    assert m.tolist() == [True, True, True, True, False, False, False, False, False, False]


def test_prompt_mask_window_starting_inside_prompt():
    t = np.array([50, 51, A, 60, E, EOS, U, 52, A, 61])
    m = train_v8.prompt_mask(t, U, A)
    assert m.tolist() == [True, True, True, False, False, False, True, True, True, False]


def test_prompt_mask_window_starting_inside_answer_and_plain_docs():
    t = np.array([60, 61, E, EOS, 70, 71, 72])
    assert not train_v8.prompt_mask(t, U, A).any()


def test_window_applies_mask_to_targets(tmp_path):
    toks = np.array([U, 50, A, 60, 61, E, EOS, U, 52, A, 62, E, EOS], dtype=np.uint32)
    toks.tofile(tmp_path / "s.bin")
    np.save(tmp_path / "s.idx.npy", np.array([0, 7], dtype=np.int64))
    src = train_v8.TokenSource(tmp_path, "s", False)
    train_v8.MASK_PROMPT = (U, A)
    try:
        x, y, _ = src.window(0, 12)
    finally:
        train_v8.MASK_PROMPT = None
    kept = [int(v) for v in y.tolist() if v != -100]
    # Only answer tokens (and <|end|>, EOS within the doc) keep a loss; prompts and the doc break do not.
    assert kept == [60, 61, E, EOS, 62, E, EOS]


def test_anneal_factor():
    f = train_v8.anneal_factor
    assert f(10, 100, 0.0, 0.1) == 1.0
    assert f(60, 100, 0.3, 0.1) == 1.0
    assert abs(f(85, 100, 0.3, 0.1) - 0.55) < 1e-9
    assert abs(f(100, 100, 0.3, 0.1) - 0.1) < 1e-9
    assert f(130, 100, 0.3, 0.1) == 0.1


def test_codespan_keeps_hyphenated_words():
    for text in ["Her mother-in-law said to her", "to-o aku migleya", "ka-ede-an mu ya kadég", "pig-atag kanaten"]:
        masked, spans = codespan.protect(text)
        assert spans == [] and masked == text, (text, spans)


def test_codespan_still_protects_flags():
    masked, spans = codespan.protect("Run ls -la and git log --oneline now")
    assert spans == ["-la", "--oneline"], spans
    assert codespan.restore(masked, spans) == "Run ls -la and git log --oneline now"


def test_fresh_optimizer_on_resume_warms_up_again():
    assert train_v8.rewarm_from(17712, resumed=True, opt_loaded=False) == 17712
    assert train_v8.rewarm_from(17712, resumed=True, opt_loaded=True) == 0
    assert train_v8.rewarm_from(0, resumed=False, opt_loaded=False) == 0
    w = train_v8.rewarm_from(17712, True, False)
    assert train_v8.lr_at(17712 - w, 6e-4, 300) == 6e-4 / 300          # first step after a fresh-optimizer resume
    assert train_v8.lr_at(17712 + 299 - w, 6e-4, 300) == 6e-4          # full LR again after the warmup
    assert train_v8.lr_at(17712, 6e-4, 300) == 6e-4                     # normal resume: no warmup
