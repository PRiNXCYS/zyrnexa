"""The show-and-learn screens: /stats, /brain, /demo, /export, /examples, the getting-started list, goodbye."""
from __future__ import annotations

import html
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from rich.markup import escape
from rich.terminal_theme import TerminalTheme
from rich.text import Text

from cli import ui
from cli.config import MODELS, ROOT
from cli.ui import C

START = [  # key, what to do
    ("code", 'Write your first function: type "def add(a, b):"'),
    ("text", "Press shift+tab for text mode and start a sentence"),
    ("retry", "Ask for another answer with /retry"),
    ("brain", "See what it was thinking with /brain"),
    ("pick", "Choose between three versions with /pick"),
    ("complete", "Fill in a file with /complete FILE:LINE"),
    ("theme", "Change the colours with /theme ice"),
    ("export", "Save the session as a page or picture with /export"),
]

EXAMPLES = [  # mode, prompt: things a small base model does reasonably well
    ("code", "def is_even(n):"),
    ("code", "def fibonacci(n):"),
    ("code", "read a json file and print the keys"),
    ("code", "class Stack:\n    def __init__(self):\n        self.items = []\n"),
    ("code", "import socket\n\ndef is_port_open(host, port):"),
    ("text", "A computer is a machine that"),
    ("text", "The old lighthouse stood"),
    ("text", "Once upon a time, a fisherman found"),
]


def short(path: Path) -> str:
    """The path without the user's name in it: sessions get exported and posted."""
    try:
        return str(Path("~") / path.resolve().relative_to(Path.home().resolve()))
    except (ValueError, OSError):
        return str(path)


def bar(part: float, width: int) -> str:
    n = round(max(0.0, min(1.0, part)) * width * 2)
    return "━" * (n // 2) + ("╸" if n % 2 else "")


def line(console, *parts) -> None:
    t = Text.assemble(*parts)
    t.no_wrap, t.overflow = True, "ellipsis"
    console.print(t)


# ---- getting started ----------------------------------------------------------------------------
def start_list(console, tried: list[str]) -> None:
    done = sum(k in tried for k, _ in START)
    with ui.Box(console, "Getting started", f"{done} of {len(START)}") as box:
        for key, what in START:
            line(box, ("✓ ", C.good) if key in tried else ("○ ", C.faint), (what, C.dim if key in tried else C.text))


def next_start(tried: list[str]) -> str:
    return next((what for key, what in START if key not in tried), "")


def examples(console) -> None:
    with ui.Box(console, "Examples", "/examples 2 runs number 2") as box:
        for i, (mode, prompt) in enumerate(EXAMPLES, 1):
            first = " ".join(prompt.split("\n")[0:1]) + (" ..." if prompt.strip().count("\n") else "")
            line(box, (f"{i}  ", C.accent), (f"{mode:<6}", ui.mode_color(mode)), (first, C.text))


# ---- stats and brain ----------------------------------------------------------------------------
def memory_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return None


def stats(console, sess) -> None:
    e = sess.engine
    mem = memory_mb()
    size = (ROOT / MODELS[sess.model_name]).stat().st_size / 1e6
    facts = [
        ("model", f"{sess.model_name} · {e.params / 1e6:.0f}M parameters · {size:,.0f} MB file"),
        ("shape", f"{e.cfg.n_layers} layers · {e.cfg.n_heads} heads · {e.cfg.d_model} wide"),
        ("knows", f"{e.cfg.vocab_size:,} word pieces · remembers {e.ctx:,} at a time"),
        ("trained", f"{e.step:,} steps, from zero"),
    ]
    if mem:
        facts.append(("memory", f"{mem:,.0f} MB in use"))
    made, free = getattr(sess, "ahead", (0, 0))
    if free:
        facts.append(("ahead", f"⚡ {free} of {made} tokens were guessed ahead and confirmed ({free / made:.0%} came free)"))
    with ui.Box(console, "Stats", sess.model_name) as box:
        for k, v in facts:
            line(box, (f"{k:<9}", C.dim), (v, C.text))
        box.print()
        if not sess.speeds:
            box.print(f"[{C.dim}]Speed: ask something first, then each answer gets a bar here.[/]")
            return
        recent = list(enumerate(sess.speeds, 1))[-10:]
        top = max(rate for _, (_, _, rate) in recent) or 1
        line(box, ("Speed", f"bold {C.accent}"), ("  tokens per second, latest answers", C.dim))
        for i, (tokens, _, rate) in recent:
            line(box, (f"{i:>3} ", C.faint), (f"{rate:>3.0f} ", C.text), (f"{bar(rate / top, 24):<24}", C.good),
                 (f" {tokens} tokens", C.dim))


def show_word(word: str) -> str:
    """A token as something visible: line breaks and runs of spaces get names."""
    if word and not word.strip(" "):
        return "space" if len(word) == 1 else f"{len(word)} spaces"
    return word.strip(" ").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def brain(console, steps, count: int) -> None:
    with ui.Box(console, "Five favourites at each step", "› is the word it used") as box:
        for i, s in enumerate(steps[:count], 1):
            row = [(f"{i:>3} ", C.faint), (f"{s.prob:>4.0%} ", C.text), (f"{bar(s.prob, 8):<8}  ", C.good)]
            used = False
            for word, p in s.top:
                hit = not used and word == s.word
                used = used or hit
                row.append(((("›" if hit else "") + show_word(word)), f"bold {C.accent}" if hit else C.dim))
                row.append((f" {p:.0%}   ", C.faint))
            if not used:
                row[3:3] = [("›" + show_word(s.word), f"bold {C.warn}"), ("  over  ", C.faint)]
            line(box, *row)
        if len(steps) > count:
            box.print(f"[{C.dim}]{len(steps) - count} more steps: /brain {len(steps)} shows all[/]")
        box.print(f"[{C.dim}]Percentages are the model's own. /temp above 0 lets it pick a less likely word.[/]")


# ---- goodbye ------------------------------------------------------------------------------------
def goodbye(console, sess) -> None:
    if not sess.speeds:
        console.print(f"  [{C.dim}]bye[/]")
        return
    tokens, secs = sum(t for t, _, _ in sess.speeds), sum(s for _, s, _ in sess.speeds)
    mins = int((time.time() - sess.started) // 60)
    n = len(sess.speeds)
    with ui.Box(console, "See you soon", f"{mins} min" if mins else "under a minute") as box:
        parts = []
        for v, k in [(str(n), "answer" if n == 1 else "answers"), (f"{tokens:,}", "tokens"),
                     (f"{tokens / secs if secs else 0:.0f}", "tokens per second")]:
            parts += [(v, f"bold {C.accent}"), (f" {k}     ", C.dim)]
        line(box, *parts)


# ---- demo ---------------------------------------------------------------------------------------
DEMO = [
    ("Hi, I'm ZYRNEXA, a language model trained from zero. I write code.", "def is_even(n):"),
    ("This is how I chose each word.", "/brain 6"),
    ("I continue plain text too.", "/mode text"),
    ("", "A computer is a machine that"),
    ("I come in other colours.", "/theme ice"),
    ("And I run on an ordinary laptop, no internet needed.", "/stats"),
]


def demo(console, sess) -> None:
    """Runs by itself, with the same answers every time. Ctrl+C ends it; your settings come back after."""
    keep = (sess.mode, sess.s.temperature, sess.s.max_new_tokens, sess.theme)
    sess.quiet = True
    sess.s.temperature, sess.s.max_new_tokens, sess.mode = 0.0, 60, "code"
    try:
        for say, typed in DEMO:
            if say:
                console.print(f"\n  [bold {C.accent}]{say}[/]")
                time.sleep(1.2)
            console.print(f" [bold {C.accent}]›[/] ", end="")
            for ch in typed:
                console.print(ch, end="", markup=False)
                time.sleep(0.035)
            console.print()
            time.sleep(0.4)
            sess.command(typed) if typed.startswith("/") else sess.ask(typed)
            if sess.job and sess.job.stats.stop == "stopped":
                raise KeyboardInterrupt
            time.sleep(1.5)
    except KeyboardInterrupt:
        console.print(f"\n  [{C.dim}]demo stopped[/]")
    finally:
        sess.mode, sess.s.temperature, sess.s.max_new_tokens, sess.theme = keep
        ui.set_theme(sess.theme)
        sess.quiet = False
    console.print(f"\n  [{C.dim}]End of the demo. Your turn.[/]")


# ---- export -------------------------------------------------------------------------------------
PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ZYRNEXA session</title><style>
body {{ margin: 0; background: %(page)s; color: %(text)s; }}
pre {{ margin: 0 auto; padding: 32px 24px; width: max-content; max-width: 100%%; box-sizing: border-box; overflow-x: auto;
  font: 15px/1.2 "Cascadia Mono", Consolas, Menlo, "DejaVu Sans Mono", monospace; }}
</style></head><body><pre>{code}</pre></body></html>"""


def page(tape) -> str:
    rgb = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (C.page, C.text)]
    theme = TerminalTheme(*rgb, [(0, 0, 0)] * 8)  # "default" colours become the page's, not black on white
    return tape.export_html(theme=theme, clear=False, inline_styles=True, code_format=PAGE % {"page": C.page, "text": C.text})


def find_browser() -> str | None:
    for base in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        for exe in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe"):
            p = Path(os.environ.get(base, "")) / exe
            if os.environ.get(base) and p.is_file():
                return str(p)
    return None


def picture(tape, target: Path) -> str:
    """Photograph the page with the browser that is already installed. Returns an error, or ''."""
    exe = find_browser()
    if not exe:
        return "a picture needs Chrome or Edge; use a .html name instead"
    source = page(tape)
    text = html.unescape(re.sub(r"<[^>]+>", "", source.split("<pre>", 1)[1].split("</pre>")[0]))
    rows = text.rstrip().split("\n")
    size = f"{max(map(len, rows)) * 9 + 80},{min(len(rows) * 18 + 90, 16000)}"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        src, shot = Path(tmp) / "s.html", Path(tmp) / "s.png"
        src.write_text(source, encoding="utf-8")
        try:
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp}/profile",
                            f"--window-size={size}", f"--screenshot={shot}", src.as_uri()],
                           capture_output=True, timeout=40)
        except (OSError, subprocess.TimeoutExpired) as err:
            return f"the browser did not answer ({type(err).__name__})"
        if not shot.is_file():
            return "the browser made no picture; use a .html name instead"
        target.write_bytes(shot.read_bytes())
    return ""


def export(console, target: Path) -> bool:
    try:
        if target.suffix.lower() == ".png":
            with console.status(f"[{C.dim}]taking the picture...[/]", spinner="dots", spinner_style=C.accent):
                error = picture(console.tape, target)
        elif target.suffix.lower() in (".html", ".htm"):
            target.write_text(page(console.tape), encoding="utf-8")
            error = ""
        else:
            error = "use a name ending in .html or .png"
    except OSError as err:
        error = str(err)
    if error:
        console.print(f"[{C.warn}]could not export: {escape(error)}[/]")
        return False
    console.print(f"  [{C.dim}]session saved to {escape(short(target))}[/]")
    return True
