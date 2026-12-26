"""Fast checks of the terminal design; no model needed."""
import io
import time

import pytest
from rich.console import Console
from rich.text import Text

from cli import ui
from cli.config import LOAD_STEPS, Stats


def make(width=60):
    return Console(file=io.StringIO(), force_terminal=True, color_system="truecolor", width=width, record=True,
                   legacy_windows=False)


def test_code_has_no_black_text():
    view = ui.StreamView(make(), Stats(), "def f(x):\n    return x + 1\n", ui.lexer_for(None))
    colors = [s.style.color for line in view._styled() for s in line.spans if not isinstance(s.style, str)]
    assert all(s.style.bgcolor is None for line in view._styled() for s in line.spans)
    assert colors and all(c is None or c.triplet.hex != "#000000" for c in colors)


def test_stream_returns_only_new_text():
    st = Stats(new_tokens=3, seconds=1.0, stop="end")
    given, pieces = "def f(x):\n", ["    ret", "urn [red]", " + 1\n\n"]
    assert ui.StreamView(make(), st, given, ui.lexer_for(None)).run(iter(pieces)) == "".join(pieces)


def test_ctrl_c_keeps_what_was_written():
    def pieces():
        yield "half an "
        raise KeyboardInterrupt
    con = make()
    assert ui.StreamView(con, Stats(new_tokens=2)).run(pieces()) == "half an "
    assert "stopped by you" in con.export_text()


@pytest.mark.parametrize("width", [30, 50, 100])
def test_logo_fits(width):
    con = make(width)
    con.print(ui.Intro(width, animate=False).frame(0))
    assert all(len(line.rstrip()) <= width for line in con.export_text().splitlines())


def test_intro_ticks_every_step_and_returns_the_model():
    def load(on_step):
        for key, _ in LOAD_STEPS:
            on_step(key, "ok")
        return "model"
    con = make(100)
    t0 = time.perf_counter()
    assert ui.Intro(100).play(con, load) == "model"
    assert time.perf_counter() - t0 < 2.5
    assert "✓ ready in" in con.export_text()


def test_intro_shows_the_failed_step_and_raises():
    def load(on_step):
        on_step("engine", "ok")
        raise ValueError("bad file")
    con = make(100)
    with pytest.raises(ValueError, match="bad file"):
        ui.Intro(100, animate=False).play(con, load)
    assert "× Open the weights" in con.export_text()


@pytest.mark.parametrize("width", [30, 42, 89, 100, 160])
def test_intro_never_wraps(width):
    """A wrapped frame, or one that changes height, would leave torn copies of itself on screen."""
    intro = ui.Intro(width)
    heights = set()
    for n, (key, _) in enumerate([("", "")] + LOAD_STEPS):
        if key:
            intro.step(key, "a rather long detail about this step " * 3)
        for t in (0, 0.5, 1.3, 1.9, 5.0):
            con = make(width)
            con.print(intro.frame(t))
            lines = con.export_text().splitlines()
            heights.add(len(lines))
            assert all(len(ln) <= width for ln in lines)
    assert len(heights) == 1  # steady while loading
    intro.ready, intro.animate, intro.took = True, False, 4.2
    con = make(width)
    con.print(intro.frame(9))
    done = con.export_text().splitlines()
    assert all(len(ln) <= width for ln in done)
    if intro.hud:  # when ready the panels fold away into one summary line (shrinking redraws cleanly)
        assert len(done) < min(heights) and "ready in 4.2s" in done[-1]
    else:
        heights.add(len(done))
        assert len(heights) == 1
    assert intro.hud == (width >= ui.Intro.HUD_WIDTH)
    if not intro.hud:
        assert heights == {len(intro.art) + 5}


def taped(width):
    """Like the app's console: its tape holds only what stays on screen, not the redrawn frames."""
    return ui.TapeConsole(file=io.StringIO(), force_terminal=True, color_system="truecolor", width=width,
                          legacy_windows=False)


def test_answer_has_no_empty_tail_and_fits():
    con = taped(50)
    st = Stats(new_tokens=3, seconds=1.0, stop="stop")
    ui.StreamView(con, st, "def f(x):\n", ui.lexer_for(None)).run(iter(["    return x\n", "\n\n"]))
    kept = con.tape.export_text().split("\n")
    foot = max(i for i, ln in enumerate(kept) if "finished" in ln)
    assert "return x" in "".join(kept[foot - 3:foot])
    assert all(len(ln.rstrip("\n")) <= 50 for ln in kept)


@pytest.mark.parametrize("theme", list(ui.THEMES))
def test_code_colours_are_easy_to_read(theme):
    """WCAG contrast of at least 4.5 for every code colour on its card."""
    def light(c):
        v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    p = ui.THEMES[theme][0]
    for name in ("text", "dim", "accent", "good", "info", "warn"):
        a, b = sorted((light(getattr(p, name)), light(p.menu)))
        assert (b + 0.05) / (a + 0.05) >= 4.5, name


@pytest.mark.parametrize("width", [24, 50, 100, 160])
def test_frames_line_up(width):
    con = taped(width)
    ui.StreamView(con, Stats(new_tokens=9, seconds=1.0, stop="length"), "def f(x):\n", ui.lexer_for(None),
                  title="a_rather_long_file_name.py:120").run(iter(["    return 'ab' * x\n" + "y" * 200]))
    with ui.Box(con, "Title", "right side") as box:
        box.print("word " * 60)
        box.print("[bold]x[/]")
    rows = [r for r in con.tape.export_text().split("\n") if r.lstrip().startswith(("┃", "┏", "┗"))]
    assert len({len(r.rstrip()) for r in rows}) == 1, rows
    assert len(rows[0].rstrip()) <= width


def test_column_indents_every_line_and_keeps_escape_codes():
    out = io.StringIO()
    f = ui._Indented(out, lambda: 3)
    f.write("\x1b]0;title\x07\x1b[1mab")
    f.write("c\n\n\r\x1b[1A\x1b[2Kd")
    assert out.getvalue() == "\x1b]0;title\x07\x1b[1m   abc\n\n\r\x1b[1A\x1b[2K   d"


@pytest.mark.parametrize("wide,margin", [(180, 40), (100, 0), (60, 0)])
def test_column_is_centered(wide, margin):
    con = taped(wide)
    con.center()
    assert (con.width, con.margin()) == (min(wide, 100), margin)
    with ui.Box(con, "Title") as box:
        box.print("x")
    rows = Text.from_ansi(con.file.getvalue()).plain.rstrip("\n").split("\n")
    assert all(r.startswith(" " * margin + ch) for r, ch in zip(rows, "┏┃┗"))
