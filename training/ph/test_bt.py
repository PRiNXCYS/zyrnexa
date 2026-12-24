"""Tests for back-translation (bt_decode, bt_pool, bt_run, bt_filter). Run: .venv/Scripts/python -m pytest -q training/ph/test_bt.py
ZX_SLOW=1 ZX_PH_CKPT=<latest.pt> ZX_PH_TOK=<tokenizer.json> also checks the real model against eval_ph.translate."""
import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
for sub in ("model/v8", "tokenizer/v8", "training/v8"):
    sys.path.insert(0, str(ROOT / sub))
from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402
import bt_decode  # noqa: E402
import bt_pool  # noqa: E402
import bt_run  # noqa: E402


# ---------------------------------------------------------------- bt_decode
def tiny(seed: int = 0, vocab: int = 300) -> ZyrnexaModelV8:
    """Same structure as the PH preset (GQA 3 query heads per K/V head, QK-norm, all-global), tiny sizes."""
    torch.manual_seed(seed)
    m = ZyrnexaModelV8(ZyrnexaConfigV8(vocab_size=vocab, context_length=64, d_model=48, n_layers=3, n_heads=6,
                                       n_kv_heads=2, ff_hidden=96, window=0, mtp_heads=0))
    with torch.no_grad():  # bigger weights than the 0.02 init, so greedy choices are clear-cut (no float near-ties)
        for p in m.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.25)
    return m.eval()


def ref_generate(m, prompt, limit, eos):
    out = m.generate(torch.tensor([prompt]), max_new_tokens=limit, temperature=0, eos_id=eos)[0, len(prompt):].tolist()
    finished = eos is not None and eos in out
    return (out[:out.index(eos)] if finished else out), finished


def ref_logprob(m, prompt, answer):
    seq = torch.tensor([prompt + answer])
    with torch.no_grad():
        logits, _ = m(seq)
    lp = torch.log_softmax(logits[0].float(), -1)
    return sum(float(lp[len(prompt) - 1 + i, t]) for i, t in enumerate(answer))


PROMPTS = [[70 + (i * 7 + j * 3) % 200 for j in range(n)] for i, n in enumerate([1, 4, 9, 2, 7, 5, 3])]
LIMITS = [3, 12, 5, 12, 1, 8, 12]


def pick_eos(m):
    full, _ = ref_generate(m, PROMPTS[1], 12, None)
    return full[5]


def test_generate_matches_reference_with_eos_and_compaction():
    m = tiny()
    eos = pick_eos(m)
    dec = bt_decode.FastDecoder(m)
    got = dec.generate(PROMPTS, LIMITS, eos)
    n_finished = 0
    for p, lim, g in zip(PROMPTS, LIMITS, got):
        want, fin = ref_generate(m, p, lim, eos)
        assert g["tokens"] == want
        assert g["finished"] == fin
        n_finished += fin
    assert n_finished >= 1, "test needs at least one row that stops on eos"
    assert dec.compactions >= 1, "test needs the compaction path"


def test_generate_logprob_equals_teacher_forced():
    m = tiny(1)
    eos = pick_eos(m)
    got = bt_decode.FastDecoder(m).generate(PROMPTS, LIMITS, eos)
    for p, g in zip(PROMPTS, got):
        ans = g["tokens"] + ([eos] if g["finished"] else [])
        assert g["n"] == len(ans)
        assert abs(g["logprob"] - ref_logprob(m, p, ans)) < 1e-3


def test_score_matches_forward():
    m = tiny(2)
    rng = random.Random(0)
    prompts = [[rng.randrange(64, 300) for _ in range(rng.randint(1, 12))] for _ in range(6)]
    answers = [[rng.randrange(64, 300) for _ in range(rng.randint(1, 10))] for _ in range(6)]
    got = bt_decode.FastDecoder(m).score(prompts, answers)
    for p, a, g in zip(prompts, answers, got):
        assert g["n"] == len(a)
        assert abs(g["logprob"] - ref_logprob(m, p, a)) < 1e-3


def test_score_chunked_head_is_the_same():
    m = tiny(4)
    rng = random.Random(1)
    prompts = [[rng.randrange(64, 300) for _ in range(rng.randint(1, 9))] for _ in range(5)]
    answers = [[rng.randrange(64, 300) for _ in range(rng.randint(1, 9))] for _ in range(5)]
    dec = bt_decode.FastDecoder(m)
    a, b = dec.score(prompts, answers), dec.score(prompts, answers, head_chunk=3)
    for x, y in zip(a, b):
        assert abs(x["logprob"] - y["logprob"]) < 1e-6 and x["n"] == y["n"]


def test_batch_order_does_not_change_results():
    m = tiny(3)
    eos = pick_eos(m)
    dec = bt_decode.FastDecoder(m)
    a = dec.generate(PROMPTS, LIMITS, eos)
    order = list(range(len(PROMPTS)))[::-1]
    b = dec.generate([PROMPTS[i] for i in order], [LIMITS[i] for i in order], eos)
    for k, i in enumerate(order):
        assert b[k]["tokens"] == a[i]["tokens"]


def test_rejects_too_long_and_bad_limits():
    m = tiny()
    dec = bt_decode.FastDecoder(m)
    with pytest.raises(ValueError):
        dec.generate([[70] * 60], 10, 3)
    with pytest.raises(ValueError):
        dec.generate([[70]], [0], 3)
    with pytest.raises(ValueError):
        dec.score([[70]], [[]])


@pytest.mark.skipif(os.environ.get("ZX_SLOW") != "1", reason="real checkpoint test: set ZX_SLOW=1")
def test_real_model_matches_eval_translate():
    import codespan
    import eval_ph
    from tokenizer_v8 import ZyrnexaTokenizerV8
    st = torch.load(os.environ["ZX_PH_CKPT"], map_location="cpu", weights_only=True)
    m = ZyrnexaModelV8(ZyrnexaConfigV8(**st["config"]))
    m.load_state_dict(st["model"])
    m.eval()
    tok = ZyrnexaTokenizerV8.load(Path(os.environ["ZX_PH_TOK"]))
    rows = [json.loads(l) for l in open(ROOT / "data/ph/eval/bible_test.jsonl", encoding="utf-8")]
    pick = [r for r in rows if r["lang"] in ("tgl", "ilo")][:3]
    cases = [(r["lang"], "eng", r["src"]) for r in pick] + [("eng", r["lang"], r["en"]) for r in pick]
    want = [eval_ph.translate(m, tok, s, t, x, max_new=96, device="cpu", raw=True) for s, t, x in cases]
    prompts = [tok.encode_with_special(eval_ph.prompt(s, t, codespan.protect(x)[0])) for s, t, x in cases]
    got = bt_decode.FastDecoder(m).generate(prompts, 96, eval_ph.END_ID)
    for w, g in zip(want, got):
        assert tok.decode(g["tokens"]).strip() == w


# ---------------------------------------------------------------- bt_pool
EN_DOC = ("Manila is the capital of the Philippines. It is one of the most densely populated cities in the world. "
          "Dr. Jose Rizal studied in Spain and Germany before he went home. The city lies on the eastern shore of "
          "Manila Bay. Its port is among the busiest in the country. Many people travel there for work every day.\n"
          "* a list item that must be skipped because it is a list\n"
          "The river flows through the old part of the city. Bridges connect the two banks of the river today.")
TL_DOC = ("Ang Maynila ay ang kabisera ng Pilipinas. Isa ito sa pinakamataong lungsod sa buong mundo. "
          "Nag-aral si Dr. Jose Rizal sa Espanya at Alemanya bago siya umuwi. Ang lungsod ay nasa silangang baybayin "
          "ng Look ng Maynila. Ang daungan nito ay isa sa pinakaabala sa bansa. Maraming tao ang pumupunta roon araw-araw.\n"
          "Dumadaloy ang ilog sa lumang bahagi ng lungsod. May mga tulay na nag-uugnay sa dalawang pampang ng ilog.")


def test_sentences_keep_abbreviations_and_initials():
    assert bt_pool.sentences("Dr. Jose Rizal was born in 1861. He studied in Spain.") == \
        ["Dr. Jose Rizal was born in 1861.", "He studied in Spain."]
    assert bt_pool.sentences("J. P. Laurel led the U.S. talks. Then he left.") == \
        ["J. P. Laurel led the U.S. talks.", "Then he left."]
    assert bt_pool.sentences("He said “Go home.” Then he left. and more") == ["He said “Go home.”", "Then he left. and more"]


def test_clean_group_rules():
    ok = "Manila is the capital of the Philippines and one of its oldest cities."
    assert bt_pool.clean_group(ok, "eng") == ok
    bad = ["Run `ls -la` to see the files in the folder now.", "See https://example.com for the full list of towns.",
           "The ids are 1234 5678 9012 3456 7890 1234 and 5678 here.", "Too short.",
           "He said \"go home and never come back to this town again.", "The NASA ESA JAXA CNSA ISRO NOAA list goes on.",
           "lower case start is not allowed for a sentence like this.", "A table | with | pipes | in it | here | ok."]
    for b in bad:
        assert bt_pool.clean_group(b, "eng") is None, b
    assert bt_pool.clean_group("x" * 301, "eng") is None


def test_eval_guard_catches_sentences_and_8_word_runs(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps({"lang": "tgl", "src": "Sinabi ni Yahweh sa kanya na umalis siya agad sa lungsod.",
                             "en": "Yahweh said to him that he should leave the city at once and go."}) + "\n",
                 encoding="utf-8")
    g = bt_pool.EvalGuard(p)
    assert g.overlaps("Yahweh said to him that he should leave the city at once and go.")
    assert g.overlaps("In the story, he should leave the city at once and go far away from there.")  # 8-word run
    assert not g.overlaps("Manila is the capital of the Philippines and one of its oldest cities.")


def test_validation_rule_matches_prepare_dataset_v8():
    import prepare_dataset_v8 as P
    for src in ("enwiki", "wiki_tgl", "wiki_bcl"):
        assert bt_pool.VAL_PER_MILLE.get(src, 10) == P.val_per_mille(src)
    for i in range(2000):
        t = f"doc {i}"
        h = hashlib.sha256(t.encode("utf-8")).digest()
        assert bt_pool.is_validation_doc(t, "wiki_tgl") == (int.from_bytes(h[:4], "big") % 1000 < P.val_per_mille("wiki_tgl"))


def _val_doc(base: str, source: str) -> str:
    for i in range(100000):
        t = f"{base} Ito ay ikalabing {i} na bersyon ng talata."
        if bt_pool.is_validation_doc(t, source):
            return t
    raise AssertionError


def _write_raw(d: Path, name: str, docs: list[str]):
    (d / name).mkdir(parents=True)
    with gzip.open(d / name / "part-00000.jsonl.gz", "wt", encoding="utf-8") as f:
        for t in docs:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    (d / name / "_done.json").write_text("{}")


def test_build_end_to_end(tmp_path, monkeypatch):
    raw, ev = tmp_path / "raw", tmp_path / "eval"
    en_docs = [EN_DOC.replace("Manila", f"Town{i}") for i in range(6)]
    secret = _val_doc("Ang lihim na pangungusap na ito ay hindi dapat makita kailanman sa pool.", "wiki_tgl")
    tl_docs = [TL_DOC.replace("Maynila", f"Bayan{i}") for i in range(6)] + [secret]
    _write_raw(raw, "enwiki", en_docs)
    _write_raw(raw, "wiki_tgl", tl_docs)
    (raw / "bible").mkdir()
    with gzip.open(raw / "bible" / "tgl__t.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"ref": "GEN 1:1", "src": "Sa simula ay nilikha ng Diyos ang langit at ang lupa.",
                            "en": "In the beginning God created the heavens and the earth."}) + "\n")
    ev.mkdir()
    (ev / "bible_test.jsonl").write_text(json.dumps({"lang": "tgl", "src": "Ang daungan nito ay isa sa pinakaabala sa bansa.",
                                                     "en": "Its port is among the busiest in the country."}) + "\n",
                                         encoding="utf-8")
    monkeypatch.setattr(bt_pool, "RAW", raw)
    monkeypatch.setattr(bt_pool, "EVAL", ev)
    out = tmp_path / "pool"
    s = bt_pool.build(out, {"tgl": 6}, {"tgl": 5}, seed=1)
    rows = [json.loads(l) for l in gzip.open(out / "bt_pool.jsonl.gz", "rt", encoding="utf-8")]
    assert len(rows) == s["rows"] == 11
    assert len({r["id"] for r in rows}) == 11 and len({r["text"] for r in rows}) == 11
    for r in rows:
        assert "busiest in the country" not in r["text"] and "pinakaabala" not in r["text"]  # eval guard
        assert "lihim" not in r["text"]                                                      # validation doc
        assert "list item" not in r["text"]
        assert (r["dir"], r["src_lang"], r["tgt_lang"]) in {("en2ph", "eng", "tgl"), ("ph2en", "tgl", "eng")}
    assert sum(r["dir"] == "en2ph" for r in rows) == 6
    assert json.loads((out / "lid_profiles.json").read_text())["tgl"]
    s2 = bt_pool.build(tmp_path / "pool2", {"tgl": 6}, {"tgl": 5}, seed=1)   # deterministic
    assert gzip.open(out / "bt_pool.jsonl.gz").read() == gzip.open(tmp_path / "pool2" / "bt_pool.jsonl.gz").read()
    assert s2["rows"] == 11


# ---------------------------------------------------------------- bt_run
def test_batches_cover_everything_within_budget():
    rng = random.Random(0)
    lengths = [rng.randint(5, 120) for _ in range(500)]
    extra = [bt_run.max_new_for(n) for n in lengths]
    seen = []
    for idx in bt_run.batches(lengths, extra, 6000, 64):
        assert 1 <= len(idx) <= 64
        worst = max(lengths[i] + extra[i] for i in idx)
        assert len(idx) == 1 or len(idx) * worst <= 6000
        seen += idx
    assert sorted(seen) == list(range(500))


def test_done_ids_skips_a_cut_line(tmp_path):
    p = tmp_path / "o.jsonl"
    p.write_text('{"id": "bt1"}\n{"id": "bt2"}\n{"id": "bt3', encoding="utf-8")
    assert bt_run.done_ids(p) == {"bt1", "bt2"}


def _tiny_files(tmp_path):
    import make_tokenizer_ph
    from tokenizer_v8 import ZyrnexaTokenizerV8
    text = ("Ang bata ay naglalaro sa labas ng bahay. The child is playing outside the house. " * 40)
    tok = make_tokenizer_ph.train([text], vocab_size=400)
    tok.save(tmp_path / "tok.json")
    tok = ZyrnexaTokenizerV8.load(tmp_path / "tok.json")
    torch.manual_seed(0)
    cfg = ZyrnexaConfigV8(vocab_size=tok.vocab_size, context_length=512, d_model=48, n_layers=2, n_heads=6,
                          n_kv_heads=2, ff_hidden=96, window=0, mtp_heads=0)
    m = ZyrnexaModelV8(cfg)
    torch.save({"model": m.state_dict(), "config": cfg.to_dict(), "step": 7}, tmp_path / "latest.pt")
    rows = [{"id": f"bt{i:07d}", "dir": "en2ph" if i % 2 else "ph2en", "src_lang": "eng" if i % 2 else "tgl",
             "tgt_lang": "tgl" if i % 2 else "eng",
             "text": ("The child is playing outside the house." if i % 2 else "Ang bata ay naglalaro sa labas.") + f" {i}"}
            for i in range(9)]
    with gzip.open(tmp_path / "pool.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return tok, m, rows


def test_bt_run_main_writes_every_row_once_and_resumes(tmp_path, monkeypatch):
    tok, m, rows = _tiny_files(tmp_path)
    out = tmp_path / "o.jsonl"
    base = ["bt_run.py", "--ckpt", str(tmp_path / "latest.pt"), "--tokenizer", str(tmp_path / "tok.json"),
            "--pool", str(tmp_path / "pool.jsonl.gz"), "--out", str(out), "--chunk", "4", "--batch-tokens", "4000"]
    monkeypatch.setattr(bt_run, "MAX_NEW_CAP", 6)
    monkeypatch.setattr(sys, "argv", base + ["--shard", "0", "--num-shards", "2"])
    assert bt_run.main() == 0
    got0 = [json.loads(l) for l in open(out, encoding="utf-8")]
    assert {o["id"] for o in got0} == {r["id"] for r in rows[0:4] + rows[8:9]}       # chunks 0 and 2
    monkeypatch.setattr(sys, "argv", base + ["--shard", "0", "--num-shards", "1"])  # resume: only the rest is added
    assert bt_run.main() == 0
    got = [json.loads(l) for l in open(out, encoding="utf-8")]
    assert sorted(o["id"] for o in got) == sorted(r["id"] for r in rows)
    for o in got:
        assert set(o) == {"id", "dir", "src_lang", "tgt_lang", "text", "hyp", "fin", "f_lp", "f_n", "b_lp", "b_n"}
        assert (o["b_lp"] is not None) == (o["fin"] and bool(o["hyp"]))
        assert o["f_n"] >= 1


def test_process_chunk_scores_match_direct_calls(tmp_path, monkeypatch):
    import eval_ph
    tok, m, rows = _tiny_files(tmp_path)
    m.eval()
    dec = bt_decode.FastDecoder(m)

    def prompt_ids(sl, tl, text):
        return tok.encode_with_special(eval_ph.prompt(sl, tl, text))
    # make "<|end|>" a token this random model really emits (3rd token of row 1), so rows finish and get reverse scores
    p1 = prompt_ids(rows[1]["src_lang"], rows[1]["tgt_lang"], rows[1]["text"])
    end = dec.generate([p1], 8, -1)[0]["tokens"][2]
    monkeypatch.setattr(eval_ph, "END_ID", end)
    res, _ = bt_run.process_chunk(dec, tok, rows, 4000, 4)
    n_rev = 0
    for r, o in zip(rows, res):
        p = prompt_ids(r["src_lang"], r["tgt_lang"], r["text"])
        h = prompt_ids(r["src_lang"], r["tgt_lang"], "")
        g = dec.generate([p], [bt_run.max_new_for(len(p) - len(h))], end)[0]
        assert o["hyp"] == tok.decode(g["tokens"]).strip() and o["fin"] == g["finished"]
        assert abs(o["f_lp"] - g["logprob"]) < 1e-3
        if o["b_lp"] is not None:
            n_rev += 1
            want = dec.score([prompt_ids(r["tgt_lang"], r["src_lang"], o["hyp"])],
                             [tok.encode_with_special(r["text"]) + [end]])[0]
            assert abs(o["b_lp"] - want["logprob"]) < 1e-3 and o["b_n"] == want["n"]
    assert n_rev >= 1, "test needs rows with a reverse score"


# ---------------------------------------------------------------- bt_filter
import bt_filter  # noqa: E402

CEB_DOC = ("Ang Manila mao ang kapital sa Pilipinas. Usa kini sa labing daghang tawo nga dakbayan sa kalibutan. "
           "Ang dakbayan nahimutang sa silangang baybayon sa Manila Bay. Daghang tawo ang moadto didto aron magtrabaho.")


def _prof():
    from opus_clean import profile
    return {"eng": profile([EN_DOC] * 3), "tgl": profile([TL_DOC] * 3), "ceb": profile([CEB_DOC] * 3)}


def _row(**kw):
    o = {"id": "bt0000001", "dir": "en2ph", "src_lang": "eng", "tgt_lang": "tgl",
         "text": "Manila is the capital of the Philippines and lies near Quezon City.",
         "hyp": "Ang Maynila ay ang kabisera ng Pilipinas at malapit ito sa Quezon City.",
         "fin": True, "f_lp": -10.0, "f_n": 20, "b_lp": -12.0, "b_n": 18}
    o.update(kw)
    return o


def test_filter_hard_rules_each_fire():
    prof = _prof()
    assert bt_filter.hard_reason(_row(), prof) is None
    cases = {
        "unfinished": _row(fin=False),
        "empty": _row(hyp="", b_lp=None, b_n=0),
        "ratio": _row(hyp="Ang Maynila."),
        "repeat": _row(hyp="Ang Maynila ay ang Maynila ay ang Maynila ay ang lungsod ng Quezon City sa Pilipinas."),
        "copy": _row(hyp="Manila is the capital of the Philippines and lies near Quezon City."),
        "lid": _row(hyp="The weather in the northern mountains is cold during the rainy months of the year."),
        "numbers": _row(text="Manila had 1,600 people in 1903 and lies near Quezon City.",
                        hyp="Ang Maynila ay may 1,700 na tao noong 1903 at malapit sa Quezon City."),
        "names": _row(text="Manila is near Quezon City, Pasig and Makati in Luzon.",
                      hyp="Ang lungsod ay malapit sa ibang mga lungsod sa isla ng bansa natin."),
        "bible": _row(hyp="Sinabi ni Yahweh na ang Maynila ay kabisera ng Pilipinas, malapit sa Quezon City."),
    }
    for want, o in cases.items():
        assert bt_filter.hard_reason(o, prof) == want, (want, bt_filter.hard_reason(o, prof))


def test_filter_lid_rejects_other_ph_language():
    prof = _prof()
    o = _row(hyp="Ang Manila mao ang kapital sa Pilipinas ug duol kini sa Quezon City.")  # Cebuano for a tgl target
    assert bt_filter.hard_reason(o, prof) == "lid"
    assert bt_filter.hard_reason(dict(o, tgt_lang="ceb"), prof) is None


def test_filter_select_keeps_best_share_and_drops_duplicates():
    prof = _prof()
    rows = [_row(id=f"bt{i}", f_lp=-1.0 * (i + 1) * 5, b_lp=-1.0 * (i + 1) * 5,
                 hyp=f"Ang Maynila ay ang kabisera ng Pilipinas at malapit sa Quezon City, bahagi {i}.",
                 text=f"Manila is the capital of the Philippines and lies near Quezon City, part {i}.") for i in range(8)]
    rows.append(dict(rows[0], id="btdup"))                       # same translation again
    kept, dropped, stats = bt_filter.select(rows, prof, keep=0.5)
    assert [o["id"] for o in kept] == ["bt0", "bt1", "bt2", "bt3"]  # lowest dual-CE score first
    assert stats["en2ph:tgl:dup"] == 1 and stats["en2ph:tgl:score"] == 4 and stats["en2ph:tgl:kept"] == 4


def test_training_doc_format_and_loss_mask():
    import make_tokenizer_ph
    from train_v8 import prompt_mask
    from tokenizer_v8 import SPECIAL_TOKENS
    rng = random.Random(0)
    name, doc = bt_filter.training_doc(_row(), rng)
    assert name == "bt_en2ph"
    assert doc == ("<|user|><|reserved_0|>[tgl->eng]\nAng Maynila ay ang kabisera ng Pilipinas at malapit ito sa "
                   "Quezon City.<|assistant|>Manila is the capital of the Philippines and lies near Quezon City.<|end|>")
    name2, doc2 = bt_filter.training_doc(_row(dir="ph2en", src_lang="tgl", tgt_lang="eng",
                                              text="Ang Maynila ay ang kabisera ng Pilipinas.",
                                              hyp="Manila is the capital of the Philippines."), rng)
    assert name2 == "bt_ph2en"
    assert doc2 == ("<|user|><|reserved_0|>[eng->tgl]\nManila is the capital of the Philippines.<|assistant|>"
                    "Ang Maynila ay ang kabisera ng Pilipinas.<|end|>")
    tok = make_tokenizer_ph.train([EN_DOC + TL_DOC], vocab_size=400)
    ids = np.array(tok.encode_with_special(doc) + [3])
    mask = prompt_mask(ids, SPECIAL_TOKENS["<|user|>"], SPECIAL_TOKENS["<|assistant|>"])
    a = int(np.flatnonzero(ids == SPECIAL_TOKENS["<|assistant|>"])[0])
    assert mask[: a + 1].all() and not mask[a + 1:].any()       # tag + synthetic side: no loss; real side: loss
    assert ids[1] == SPECIAL_TOKENS["<|reserved_0|>"]


def test_filter_write_raw_sources(tmp_path, monkeypatch):
    import corpus
    monkeypatch.setattr(corpus, "RAW", tmp_path)
    monkeypatch.setattr(bt_filter, "PLACEHOLDER_RATE", 0.5)
    rows = [_row(id=f"bt{i}") for i in range(10)] + [_row(id=f"bu{i}", dir="ph2en", src_lang="tgl", tgt_lang="eng",
                                                         text="Ang Maynila ay ang kabisera ng Pilipinas.",
                                                         hyp="Manila is the capital of the Philippines.") for i in range(4)]
    w = bt_filter.write(rows)
    assert w["bt_en2ph"]["docs"] == 10 and w["bt_ph2en"]["docs"] == 4
    docs = [json.loads(l) for l in gzip.open(tmp_path / "bt_en2ph" / "part-00000.jsonl.gz", "rt", encoding="utf-8")]
    assert all(d["text"].startswith("<|user|><|reserved_0|>[tgl->eng]\n") and d["lang"] == "tgl" for d in docs)
    import codespan
    with_ph = [d["text"] for d in docs if "\u27e6" in d["text"]]
    assert with_ph, "placeholder path not exercised"
    for t in with_ph:
        user, ans = t.split("<|assistant|>")
        assert codespan.PLACEHOLDER.findall(user) == codespan.PLACEHOLDER.findall(ans)
    assert json.loads((tmp_path / "bt_ph2en" / "_done.json").read_text())["documents"] == 4


# ---------------------------------------------------------------- compare_eval
import compare_eval  # noqa: E402


def test_compare_eval_chrf_matches_eval_ph_exactly():
    import eval_ph
    rng = random.Random(0)
    words = "ang bata ay naglalaro sa labas the child plays outside house".split()
    hyps = [" ".join(rng.choice(words) for _ in range(rng.randint(0, 9))) for _ in range(40)]
    refs = [" ".join(rng.choice(words) for _ in range(rng.randint(1, 9))) for _ in range(40)]
    st = [compare_eval.stats(h, r) for h, r in zip(hyps, refs)]
    assert compare_eval.chrf_from(compare_eval.total(st, range(40))) == eval_ph.chrf(hyps, refs)


def test_compare_eval_verdicts(tmp_path):
    rng = random.Random(1)
    refs = [f"the child number {i} plays outside the old house near the river" for i in range(60)]
    good = list(refs)
    bad = [" ".join(r.split()[:3]) for r in refs]
    noisy = [r if rng.random() < 0.5 else " ".join(r.split()[:-1]) for r in refs]

    def dump(name, hyps):
        sents = [{"lang": "tgl", "dir": "to_eng", "src": f"s{i}", "ref": r, "hyp": h} for i, (h, r) in enumerate(zip(hyps, refs))]
        p = tmp_path / name
        p.write_text(json.dumps({"report": {}, "sentences": sents}), encoding="utf-8")
        return str(p)
    rows = compare_eval.compare(dump("bad.json", bad), dump("good.json", good), rounds=300)
    assert rows[0]["verdict"] == "better" and rows[0]["n"] == 60
    rows = compare_eval.compare(dump("good2.json", good), dump("bad2.json", bad), rounds=300)
    assert rows[0]["verdict"] == "worse"
    rows = compare_eval.compare(dump("n1.json", noisy), dump("n2.json", noisy), rounds=300)
    assert rows[0]["verdict"] == "same (noise)" and rows[0]["diff"] == 0


# ---------------------------------------------------------------- bt_dataset
import bt_dataset  # noqa: E402


def _man(part, sources, sha="abc", vocab=32000):
    return {"part": part, "tokenizer_sha256": sha, "dtype": "uint32", "vocab_size": vocab,
            "sources": {f"{part}__{n}": {"train": {"tokens": t}, "validation": {"tokens": v}, "weight": w}
                        for n, (t, v, w) in sources.items()}}


def test_bt_dataset_shares_weight_tokens():
    s = bt_dataset.shares([_man("ph2", {"a": (100, 1, 1.0), "b": (50, 1, 2.0)}), _man("ph3", {"bt_en2ph": (200, 2, 1.0)})])
    assert s == {"ph3__bt_en2ph": 50.0, "ph2__a": 25.0, "ph2__b": 25.0}


def test_bt_dataset_checks(monkeypatch):
    monkeypatch.setitem(bt_dataset.prepare_ph.WEIGHTS, "bt_en2ph", 1.0)
    monkeypatch.setitem(bt_dataset.prepare_ph.WEIGHTS, "bt_ph2en", 1.0)
    ph2 = _man("ph2", {"wiki_tgl": (100, 1, 1.0)})
    good = _man("ph3", {"bt_en2ph": (10, 1, 1.0), "bt_ph2en": (10, 1, 1.0)})
    assert bt_dataset.check(ph2, good, "abc") == []
    assert any("tokenizer" in e for e in bt_dataset.check(ph2, _man("ph3", {"bt_en2ph": (10, 1, 1.0), "bt_ph2en": (10, 1, 1.0)}, sha="zzz"), "abc"))
    assert any("--tokenizer file" in e for e in bt_dataset.check(ph2, good, "other"))
    assert any("validation" in e for e in bt_dataset.check(ph2, _man("ph3", {"bt_en2ph": (10, 0, 1.0), "bt_ph2en": (10, 1, 1.0)}), "abc"))
    assert any("weight" in e for e in bt_dataset.check(ph2, _man("ph3", {"bt_en2ph": (10, 1, 3.0), "bt_ph2en": (10, 1, 1.0)}), "abc"))
    assert any("missing" in e for e in bt_dataset.check(ph2, _man("ph3", {"bt_en2ph": (10, 1, 1.0)}), "abc"))


# ---------------------------------------------------------------- eval_fast gate
import eval_fast  # noqa: E402


def test_gate_mean_and_max_rules():
    ref = {f"{l}_{d}_chrf": 30.0 for l in ("abc", "ceb", "hil", "ilo", "klg", "tgl") for d in ("to_eng", "from_eng")}
    rep = dict(ref)
    assert eval_fast.gate(rep, ref, 0.75, 3.0)[0]
    rep["abc_to_eng_chrf"] = 32.5                      # one small-set language off by 2.5: still fine
    assert eval_fast.gate(rep, ref, 0.75, 3.0)[0]
    rep["abc_to_eng_chrf"] = 34.0                      # one off by 4: fail
    assert not eval_fast.gate(rep, ref, 0.75, 3.0)[0]
    rep = {k: v - 1.0 for k, v in ref.items()}         # all off by 1: mean too big
    assert not eval_fast.gate(rep, ref, 0.75, 3.0)[0]
    assert not eval_fast.gate(ref, {"tgl_to_eng_chrf": 1.0}, 0.75, 3.0)[0]  # needs all 12


def test_exact_check_fast_equals_slow_on_tiny_model(tmp_path):
    tok, m, _ = _tiny_files(tmp_path)
    m.eval()
    groups = {"tgl": [{"src": "Ang bata ay naglalaro sa labas.", "en": "The child is playing outside."},
                      {"src": "Ang bata ay nasa bahay.", "en": "The child is at home."}]}
    share, bad = eval_fast.exact_check(m, tok, groups, 4, "cpu")
    assert share == 1.0 and bad == []


# ---------------------------------------------------------------- names + Bible rules (fixed after the s5 preview)
def test_names_rule_accepts_translated_and_respelled_names():
    nk = bt_filter.names_kept
    assert nk("However, only the Office of the Presidency has term limits (by the 22nd Amendment to the Constitution).",
              "Bisan pa, ang Opisina sa Kapangulohan ang adunay mga limitasyon (sa 22nd Amendment sa Konstitusyon).")
    assert nk("Open 1-3 PM Saturdays, and 10-3 PM Sundays and public holidays, except Christmas and Good Friday.",
              "Bukas 1-3 PM Sabado, kag 10-3 PM Sundays kag mga public holidays, maliban sa Pasko kag Maayong Biyernes.")
    assert nk("An libro niya rekord kan mga Katolikong paroko igdi sa Pilipinas kan panahon nin Kastila.",
              "Her book records the Catholic parishes in the Philippines during the Spanish era.")
    assert nk("Adults emerge in February and March, when the flowers open.", "Nag-uswag kan Pebrero asin Marso.")


def test_names_rule_still_drops_lost_names():
    nk = bt_filter.names_kept
    assert not nk("He migrated from Scotland to Australia with his family at age six.",
                  "Yanagaw nyagad uman si Jisus adti buwadbuwad ni Jisus na un nan pa-ede'.")
    assert not nk("During the Seven Days Battles in late June, McClellan's army was forced to retreat from Richmond.",
                  "King panaun a ita, tinuknang nang McClellan ba yang manalbe king libutad ning banwa.")


def test_bible_rule_new_spellings_and_religious_originals():
    ib = bt_filter.invented_bible
    assert ib("He was born in 1950 in a small town.", "Dun ni pig-imo' ni Kristu Jisus, wala' pa kalimi ya manga sala'.")
    assert ib("The river floods every year.", "Ang mga Israelita ay tumawid sa ilog.")
    assert ib("The river floods every year.", "Miingon ang Ginoong Dios sa ilang.")
    assert not ib("The gods of Greek mythology lived on Mount Olympus.", "Ang mga diyos ng mitolohiyang Griyego ay nanirahan sa Olympus.")
    assert not ib("The temple honours a local deity.", "Ang templo ay nagpaparangal sa isang lokal na diyos.")
    assert not ib("Diosdado Macapagal was the ninth president.", "Si Diosdado Macapagal ang ikasiyam na pangulo.")
    assert not ib("Ang simbahan ay itinayo noong 1600.", "The church was built in 1600 to honour God.")


def test_bt_dataset_suggested_weight_hits_the_share():
    ph2 = _man("ph2", {"a": (100, 1, 1.0), "b": (50, 1, 2.0)})          # 200 weighted tokens
    ph3 = _man("ph3", {"bt_en2ph": (30, 1, 1.0), "bt_ph2en": (20, 1, 1.0)})
    w = bt_dataset.suggest_weight([ph2], ph3, 0.2)
    assert w == 1.0 and abs(50 * w / (200 + 50 * w) - 0.2) < 1e-9
    assert bt_dataset.suggest_weight([ph2], _man("ph3", {}), 0.2) is None


def test_open_text_reads_plain_gzip_and_renamed_gzip(tmp_path):
    rows = [{"id": "bt0000001", "text": "Ang bata."}, {"id": "bt0000002", "text": "The child."}]
    body = "".join(json.dumps(r) + "\n" for r in rows)
    (tmp_path / "bt_pool.jsonl").write_text(body, encoding="utf-8")
    with gzip.open(tmp_path / "bt_pool.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(body)
    (tmp_path / "x.gz.tmp").write_bytes((tmp_path / "bt_pool.jsonl.gz").read_bytes())   # gzip under another name
    (tmp_path / "y.gz.tmp").write_text(body, encoding="utf-8")                         # plain under a .gz name
    for name in ("bt_pool.jsonl", "bt_pool.jsonl.gz", "x.gz.tmp", "y.gz.tmp"):
        with bt_run.open_text(tmp_path / name) as f:
            assert [json.loads(l) for l in f] == rows
