"""Tests for PH tokenizer / prep / trainer wrappers. Run: .venv/Scripts/python -m pytest -q training/ph"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tokenizer_ph  # noqa: E402
import prepare_ph  # noqa: E402
import train_ph  # noqa: E402

DOCS = ["<|user|>[ceb->eng]\nSa sinugdan gibuhat sa Dios ang langit<|assistant|>In the beginning God created<|end|>",
        "Ang Sugbo usa ka lalawigan sa Pilipinas. " * 5, "Manila is the capital of the Philippines. " * 5]


def _raw(tmp_path):
    for i, t in enumerate(DOCS):
        d = tmp_path / f"src{i}"
        d.mkdir()
        with gzip.open(d / "part-00000.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write(json.dumps({"text": t}) + "\n")
        (d / "_done.json").write_text(json.dumps({"documents": 1, "characters": len(t)}))
    return tmp_path


def test_sample_strips_chat_tags(tmp_path):
    texts = list(make_tokenizer_ph.sample(_raw(tmp_path), 1e6))
    assert len(texts) == 3 and not any("<|" in t for t in texts)


def test_train_tokenizer_specials_and_roundtrip(tmp_path):
    tok = make_tokenizer_ph.train(make_tokenizer_ph.sample(_raw(tmp_path), 1e6), vocab_size=400)
    ids = tok.encode_with_special(DOCS[0])
    assert ids[0] == 8 and 9 in ids and ids[-1] == 10
    assert tok.decode(ids, skip_special=False) == DOCS[0]


def test_prep_worker_encodes_specials(tmp_path):
    tok = make_tokenizer_ph.train(make_tokenizer_ph.sample(_raw(tmp_path), 1e6), vocab_size=400)
    path = tmp_path / "tok.json"
    tok.save(path)
    prepare_ph.P._init(str(path))
    (_, _, _, ids), = prepare_ph.work_special(([DOCS[0]], False))
    assert ids[0] == 8 and int(ids[-1]) == prepare_ph.P.EOS_ID and ids.dtype == np.uint32


def test_preset_matches_tokenizer_and_size():
    cfg = train_ph.preset(32000)
    assert cfg.vocab_size == 32000 and cfg.d_model == 768 and cfg.n_layers == 16 and cfg.mtp_heads == 0
    assert train_ph.make_preset_args(["--preset", "x"]) == ["--preset", train_ph.PRESET]


def test_vocab_from_tokenizer_file_matches_loaded(tmp_path):
    tok = make_tokenizer_ph.train(make_tokenizer_ph.sample(_raw(tmp_path), 1e6), vocab_size=400)
    path = tmp_path / "tok.json"
    tok.save(path)
    assert train_ph.vocab_of(str(path)) == tok.vocab_size


def test_source_weights_favour_translation():
    w = prepare_ph.P.weight
    assert w("bible_pairs") == 1.5 and w("bible_lid") == 2.0 and w("opus_clean") == 2.0
    assert w("enwiki") == 0.5 and w("wiki_tgl") == 1.0 and w("opus_nllb") == 0.7
    assert w("opus_clean") > w("bible_pairs") > w("wiki_tgl") > w("opus_nllb")  # human pairs first, mined web pairs least
