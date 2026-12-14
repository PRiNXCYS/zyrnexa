"""Train the PH translator with V8's trainer (training/v8/train_v8.py) at ~150M params.
Same args as train_v8.py; --preset is forced to the PH preset, sized to the tokenizer's vocab."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("training/v8", "model/v8", "tokenizer/v8"):
    sys.path.insert(0, str(ROOT / sub))
from model_v8 import PRESETS, ZyrnexaConfigV8  # noqa: E402

PRESET = "ph150M"


def preset(vocab_size: int) -> ZyrnexaConfigV8:
    return ZyrnexaConfigV8(vocab_size=vocab_size, context_length=1024, d_model=768, n_layers=16, n_heads=12,
                           n_kv_heads=4, ff_hidden=2048, window=0, mtp_heads=0)


def make_preset_args(argv: list[str]) -> list[str]:
    out, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a == "--preset":
            skip = True
            continue
        out.append(a)
    return ["--preset", PRESET] + out


def vocab_of(tok_path: str) -> int:
    from tokenizer_v8 import ZyrnexaTokenizerV8  # noqa: PLC0415
    return ZyrnexaTokenizerV8.load(Path(tok_path)).vocab_size


def main() -> int:
    argv = sys.argv[1:]
    PRESETS[PRESET] = preset(vocab_of(argv[argv.index("--tokenizer") + 1]))
    import train_v8  # noqa: PLC0415
    sys.argv = [sys.argv[0]] + make_preset_args(argv)
    return train_v8.main()


if __name__ == "__main__":
    sys.exit(main())
