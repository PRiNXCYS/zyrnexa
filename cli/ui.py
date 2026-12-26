"""How ZYRNEXA looks in the terminal: brand colours, logo, highlighted streaming, input box."""
from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, fields, replace
from typing import Callable

from pygments.lexers import get_lexer_by_name, get_lexer_for_filename
from pygments.style import Style as PygStyle
from pygments.token import Comment, Error, Keyword, Name, Number, Operator, String, Token
from pygments.util import ClassNotFound
from rich.console import Console, ConsoleDimensions, Group
from rich.control import Control
from rich.segment import Segment, Segments
from rich.live import Live
from rich.syntax import PygmentsSyntaxTheme, Syntax
from rich.style import Style
from rich.text import Span, Text

from cli.config import LOAD_STEPS, Stats


@dataclass
class Palette:
    """The first theme is the ZYRNEXA site's palette."""
    accent: str = "#d6b25e"
    text: str = "#dfe3e8"
    dim: str = "#a6adb7"
    faint: str = "#69717c"
    good: str = "#4fc28a"
    info: str = "#7cc8f2"
    warn: str = "#f0904a"
    bright: str = "#fff6d8"
    menu: str = "#171b21"
    page: str = "#0d0f12"  # background of exported pages; the terminal keeps its own
    glow: str = "#b9c0ca"  # the second colour of gradients (frame edges): silver beside the gold


THEMES = {
    "gold": (Palette(), "silver and gold, like the site"),
    "neon": (Palette("#3ee8ff", "#e2f3ff", "#9bb3c9", "#4f6a85", "#5cf2a6", "#a99bff", "#ffb35c", "#ffffff",
                     "#0b1120", "#05070d", "#ff5fd2"), "cyan and magenta light on black"),
    "ice": (Palette("#7cc8f2", "#e6f1f8", "#93a7b8", "#566878", "#7fe0d0", "#b7a6f5", "#f2a37c", "#ffffff",
                    "#101820", "#0a1016", "#b7a6f5"), "cold blues"),
    "matrix": (Palette("#39e075", "#c9f7d6", "#7fb892", "#4a7058", "#a6f04a", "#5fe0c0", "#f0c04a", "#eafff0",
                       "#0b1a10", "#050b07", "#a6f04a"), "green on black"),
    "light": (Palette("#8a6412", "#22262c", "#59616b", "#7c848e", "#1b7a4b", "#1c5fa8", "#b04a10", "#c99a2e",
                      "#eceef1", "#fbfbf9", "#1c5fa8"), "for terminals with a light background"),
}
C = replace(THEMES["gold"][0])  # the live colours; set_theme changes them in place


def set_theme(name: str) -> None:
    for f in fields(Palette):
        setattr(C, f.name, getattr(THEMES[name][0], f.name))


def mode_color(mode: str) -> str:
    return {"code": C.good, "chat": C.info}.get(mode, C.text)


COLUMN = 100  # everything lives in one column of at most this width, in the middle of the window


class _Indented:
    """A stream that starts every line `margin()` spaces in. Escape codes pass through untouched, so
    areas that rich redraws in place stay in the column too."""

    PARTS = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|[\r\n]|[^\x1b\r\n]+|\x1b")

    def __init__(self, stream, margin: Callable[[], int]):
        self.stream, self.margin, self.fresh = stream, margin, True

    def write(self, text: str) -> int:
        out = []
        for part in self.PARTS.findall(text):
            if part in "\r\n":
                self.fresh = True
            elif self.fresh and part[0] != "\x1b":
                out.append(" " * self.margin())
                self.fresh = False
            out.append(part)
        self.stream.write("".join(out))
        return len(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


class TapeConsole(Console):
    """A console that also keeps a clean copy of what stays on screen, for /export."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.tape = Console(file=open(os.devnull, "w", encoding="utf-8"), record=True, force_terminal=True,
                            color_system="truecolor", legacy_windows=False, highlight=False, width=self.width)

    centered = False

    def center(self) -> None:
        """From now on, stay in the middle column of the window."""
        self.centered = True
        self.file = _Indented(self.file, self.margin)

    def margin(self) -> int:
        return max(0, (Console.size.fget(self).width - COLUMN) // 2) if self.centered else 0

    @property
    def size(self):
        real = Console.size.fget(self)
        return ConsoleDimensions(min(real.width, COLUMN), real.height) if self.centered else real

    @size.setter
    def size(self, new) -> None:
        Console.size.fset(self, new)

    def print(self, *args, **kw):
        super().print(*args, **kw)
        self.tape.width = self.width
        self.tape.print(*args, **kw)

    def line(self, count: int = 1) -> None:  # rich calls this when a redrawn area closes: not part of the session
        super().print("\n" * (count - 1))

    # -- resizing: the terminal cannot re-centre or re-fit what it already shows, so we redraw it all --
    drawn_width = 0

    def real_width(self) -> int:
        return Console.size.fget(self).width

    def resized(self) -> bool:
        return self.is_terminal and self.centered and self.real_width() != self.drawn_width

    def replay(self) -> None:
        """Wipe the window and draw the whole session again in the middle of its new width. Lines
        wider than a narrowed window are cut, never wrapped into a mess."""
        self.drawn_width = self.real_width()
        self.file.write("\x1b[H\x1b[2J\x1b[3J")
        self.file.fresh = True
        with self.tape._record_buffer_lock:
            recorded = list(self.tape._record_buffer)
        Console.print(self, Segments(recorded), end="", crop=True, no_wrap=True, overflow="crop")
        self.file.flush()


STOP_WORDS = {"end": "finished", "stop": "finished", "length": "reached /max",
              "context": "context is full", "stopped": "stopped by you"}


def take_over(console: Console) -> Callable[[], None]:
    """Start on an empty screen with our own window title. What was there, such as the shell's banner
    and prompt, is wiped. (A separate "alternate" screen would lose scrolling back through answers.)
    Returns a function that puts the title back."""
    if not console.is_terminal:
        return lambda: None
    old = ""
    if os.name == "nt":
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetConsoleTitleW(buf, 1024):
            old = buf.value
    if isinstance(console, TapeConsole):
        console.center()
    console.file.write("\x1b[H\x1b[2J\x1b[3J")  # clear the screen and what scrolled off it
    console.file.flush()
    if isinstance(console, TapeConsole):
        console.drawn_width = console.real_width()
    console.set_window_title("ZYRNEXA")
    return lambda: console.set_window_title(old) and None


# ---- logo ---------------------------------------------------------------------------------------
_BIG = {
    "Z": "11111111 11111111 00000111 00001110 00011100 00111000 01110000 11100000 11111111 11111111",
    "Y": "11000011 11100111 01100110 00111100 00011000 00011000 00011000 00011000 00011000 00011000",
    "R": "11111100 11111110 11000111 11000011 11000111 11111110 11111100 11001110 11000111 11000011",
    "N": "11000011 11100011 11110011 11110011 11011011 11011011 11001111 11001111 11000111 11000011",
    "E": "11111111 11111111 11000000 11000000 11111100 11111100 11000000 11000000 11111111 11111111",
    "X": "11000011 11100111 01100110 00111100 00011000 00011000 00111100 01100110 11100111 11000011",
    "A": "00011000 00111100 00111100 01100110 01100110 11000011 11111111 11111111 11000011 11000011",
}
_SMALL = {
    "Z": "11111 00011 00110 01100 11000 11111",
    "Y": "11011 11011 01110 00100 00100 00100",
    "R": "11110 11011 11011 11110 11011 11011",
    "N": "11001 11101 11111 11111 11011 11001",
    "E": "11111 11000 11110 11000 11000 11111",
    "X": "11011 11011 01110 01110 11011 11011",
    "A": "01110 11011 11011 11111 11011 11011",
}
Cell = tuple[str, str]  # a character and its style; an empty cell is (" ", "")


def _mix(a: str, b: str, part: float) -> str:
    pairs = [(int(a[i:i + 2], 16), int(b[i:i + 2], 16)) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * part):02x}" for x, y in pairs)


def gradient(text: str, a: str, b: str, bold: bool = False) -> Text:
    """text coloured from a (left) to b (right)."""
    out = Text()
    last = max(1, len(text) - 1)
    for i, ch in enumerate(text):
        out.append(ch, f"{'bold ' if bold else ''}{_mix(a, b, i / last)}")
    return out


def logo(width: int) -> list[list[Cell]]:
    """The wordmark as a grid of cells: light runs from the first colour to the glow across it and
    fades from bright at the top. Two pixel rows share one terminal row."""
    font = _BIG if width >= 74 else _SMALL if width >= 46 else None
    if font is None:
        return [[(ch, f"bold {C.accent if ch in 'EX' else C.text}") for ch in "ZYRNEXA"]]
    gap = 2 if font is _BIG else 1
    tall = len(font["Z"].split())
    pixels: list[list[str]] = []
    for y in range(tall):
        row: list[str] = []
        for n, ch in enumerate("ZYRNEXA"):
            top = C.accent if ch in "EX" else C.text
            ink = _mix(_mix(top, C.bright, 0.35), _mix(top, C.faint, 0.75), y / (tall - 1))
            row += [ink if bit == "1" else "" for bit in font[ch].split()[y]] + [""] * (gap if n < 6 else 0)
        pixels.append(row)
    grid = []
    for upper, lower in zip(pixels[::2], pixels[1::2]):
        grid.append([("▀", f"{a} on {b}") if a and b else ("▀", a) if a else ("▄", b) if b else (" ", "")
                     for a, b in zip(upper, lower)])
    return grid


# ---- intro --------------------------------------------------------------------------------------
def host_facts() -> str:
    """The machine in a few words, e.g. "Intel Core i5-8250U · 8 threads · 8 GB". Never raises."""
    name = ""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    except (ImportError, OSError):
        import platform
        name = platform.processor()
    name = re.sub(r"\((R|TM)\)|CPU|@.*|\d+(th|rd|nd|st) Gen", "", name or "CPU", flags=re.I)
    parts = [" ".join(name.split()) or "CPU", f"{os.cpu_count() or 1} threads"]
    try:
        import ctypes

        class Mem(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                        ("total", "free", "ptotal", "pfree", "vtotal", "vfree", "efree")]
        m = Mem()
        m.len = ctypes.sizeof(Mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            parts.append(f"{round(m.total / 2**30)} GB")
    except (AttributeError, OSError):
        pass
    return " · ".join(parts)


class Intro:
    """Random 0s and 1s settle into the wordmark, the way the model itself began as random numbers.
    Under it one line fills up with the real loading steps. The model loads in a second thread
    meanwhile, so the show fills the wait. Every frame has the same height, or redrawing would tear."""

    NOISE = 0.5        # seconds of pure noise
    DRAW = 2.0         # by then every cell has settled
    SHINE_EVERY = 2.8  # after that a glint crosses the wordmark until the model is ready
    TAGLINE = "built from zero · running on your CPU"

    HUD_WIDTH = 90  # from this width the intro is the full control-room layout
    FPS = 15

    def __init__(self, width: int, animate: bool = True, with_logo: bool = True, hud: bool | None = None):
        self.width, self.animate = width, animate
        self.art = logo(width) if with_logo else []
        self.hud = bool(self.art) and width >= self.HUD_WIDTH if hud is None else hud and bool(self.art) and width >= self.HUD_WIDTH
        self.host = host_facts() if self.hud else ""
        self._still: list[Text] | None = None  # the settled top rows, see _top
        self._still_segs: list[list[Segment]] | None = None
        self._dots: list[list[tuple[int, int]]] = []
        self._panel_key: tuple = ()
        self._panel_segs: list[list[Segment]] = []
        self.clock = time.strftime("%H:%M")
        self.done: dict[str, tuple[str, float]] = {}  # step -> (detail, seconds it took)
        self.at: dict[str, float] = {}  # step -> when it finished, seconds after the start
        self.failed = self.ready = False
        self.t0 = self.step_start = time.perf_counter()
        self.took = 0.0

    def step(self, key: str, detail: str) -> None:
        now = time.perf_counter()
        self.done[key] = (detail, now - self.step_start)
        self.at[key] = now - self.t0
        self.step_start = now

    def _center(self, t: Text) -> Text:
        t.truncate(max(1, self.width - 1), overflow="ellipsis")
        pad = (self.width - t.cell_len) // 2 if self.art else 2
        return Text.assemble(" " * max(0, min(pad, self.width - 1 - t.cell_len)), t)

    @staticmethod
    def _chance(x: int, y: int, tick: int) -> float:
        n = (x * 73856093) ^ (y * 19349663) ^ (tick * 83492791)
        n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
        return ((n ^ (n >> 16)) & 0xFFFF) / 0xFFFF

    def _logo(self, t: float) -> list[Text]:
        rows = []
        wide = len(self.art[0]) if self.art else 0
        hud = wide + 6 <= self.width - 1  # room for the corner marks either side
        tick = int(t * 14)
        glint = ((t - self.DRAW) % self.SHINE_EVERY) / 0.8 * (wide + 12) if t >= self.DRAW else -99
        for y, cells in enumerate(self.art):
            row = Text()
            for x, (ch, style) in enumerate(cells):
                if self.animate and t < self.DRAW:
                    settles = self.NOISE + (self.DRAW - self.NOISE - 0.12) * (0.65 * x / wide + 0.35 * self._chance(x, y, 1))
                    if t < settles:
                        thick = min(1.0, 0.25 + t / self.NOISE)  # the noise swells first
                        if self._chance(x, y, tick + 7) > thick * (0.85 if ch != " " else 0.55):
                            row.append(" ")
                        else:
                            near = settles - t < 0.18
                            row.append("01"[self._chance(y, x, tick) > 0.5], C.accent if near else
                                       C.dim if ch != " " else C.faint)
                        continue
                    if t < settles + 0.12 and ch != " ":
                        style = C.bright
                elif self.animate and ch != " " and 0 <= glint - x - 2 * (len(self.art) - y) < 4:
                    style = C.bright
                row.append(ch, style)
            if hud:
                last = len(self.art) - 1
                left = "┏╸" if y == 0 else "┗╸" if y == last else "  "
                right = "╺┓" if y == 0 else "╺┛" if y == last else "  "
                row = Text.assemble((left, C.accent), "  ", row, "  ", (right, C.glow))
            rows.append(self._center(row))
        return rows

    def _tagline(self, t: float) -> Text:
        shown = len(self.TAGLINE) if not self.animate else int(max(0.0, t - 1.0) / 0.9 * len(self.TAGLINE))
        line = self._center(gradient(self.TAGLINE, C.dim, _mix(C.dim, C.glow, 0.5)))  # centred as a whole, then revealed
        pad = line.cell_len - min(len(self.TAGLINE), line.cell_len)
        return line[:pad + shown] if shown else Text()

    def _progress(self) -> list[Text]:
        if self.ready:
            size = self.done.get("network", ("", 0))[0]
            speed = self.done.get("warm", ("", 0))[0].split(" tokens")[0]
            return [Text(), self._center(Text.assemble(("✓ ready", f"bold {C.good}"),
                                                       (f" in {self.took:.1f}s", C.dim), (f"  ·  {size}" if size else "", C.dim),
                                                       (f"  ·  ⚡ {speed} tok/s" if speed else "", C.accent)))]
        now = next((k for k, _ in LOAD_STEPS if k not in self.done), None)
        part = 4 if self.width >= 40 else 2
        bar = Text()
        for key, _ in LOAD_STEPS:
            pulse = int((time.perf_counter() - self.t0) * 8) % part if self.animate else -1
            for i in range(part):
                at = (LOAD_STEPS.index((key, dict(LOAD_STEPS)[key])) * part + i) / max(1, len(LOAD_STEPS) * part - 1)
                bar.append("▰" if key in self.done else "▱", _mix(C.accent, C.glow, at) if key in self.done else
                           C.warn if key == now and self.failed else C.bright if key == now and i == pulse else C.faint)
            bar.append(" ")
        bar.right_crop(1)
        label = dict(LOAD_STEPS).get(now, "")
        done = len(self.done)
        text = Text.assemble(("× " if self.failed else "", C.warn), (label, C.warn if self.failed else C.text),
                             (f"  {min(done + 1, len(LOAD_STEPS))}/{len(LOAD_STEPS)}", C.faint))
        return [self._center(bar), self._center(text)]

    def __rich_console__(self, console, options):
        t = time.perf_counter() - self.t0
        if not self.hud or self.ready:
            yield from console.render(self.frame(t), options)
            return
        for segs in self._fast(console, t):
            yield from segs
            yield Segment.line()

    def _fast(self, console, t: float) -> list[list[Segment]]:
        """The control-room frame as ready-made pieces of terminal text. Turning styled text into
        terminal text is the slow part of drawing, so what does not change is turned only once:
        the settled wordmark and grid (only the dots under the scanning light are re-coloured),
        and the panels until something in them changes."""
        render = lambda text: list(text.render(console, end=""))  # noqa: E731
        settled = not self.animate or t >= self.DRAW + 1.0
        if settled and self._still is not None:
            if self._still_segs is None:
                self._still_segs = [render(r) for r in self._still]
                self._dots = []
                for segs in self._still_segs:
                    x, found = 0, []
                    for i, seg in enumerate(segs):
                        if seg.text == "·":
                            found.append((i, x))
                        x += seg.cell_length
                    self._dots.append(found)
            top = [list(segs) for segs in self._still_segs]
            if self.animate and not self.ready:
                sweep = ((t * 38) % (self._w() + 30)) - 15
                for y in range(1, len(top)):
                    for i, x in self._dots[y]:
                        near = abs(x - sweep - (y - 1) * 0.6)
                        if near < 6:
                            top[y][i] = Segment("·", Style(color=_mix(C.accent, C.faint, near / 6)))
        else:
            top = [render(r) for r in self._top(t)]
        key = (len(self.done), self.failed, self.ready, int(t * 8) % 4 if self.animate else -1,
               int(t * 16) if self.animate and ("network" in self.done or any(t - a < 0.6 for a in self.at.values())) else -1)
        if key != self._panel_key:
            self._panel_key, self._panel_segs = key, [render(r) for r in self._bottom(t)]
        return top + self._panel_segs

    def frame(self, t: float) -> Group:
        if self.hud:
            return self._hud(t)
        head = [*self._logo(t), Text(), self._tagline(t), Text()] if self.art else []
        return Group(*head, *self._progress())

    # -- the control-room layout: status strip, wordmark on a scanned grid, boot log and core panel --
    def _w(self) -> int:
        return min(self.width, COLUMN) - 1

    def _grid(self, row: Text, y: int, t: float, sweep: bool = True) -> Text:
        """Fill the empty cells of a full-width row with a faint dot grid. While loading, a band of
        light sweeps across it, like a scanner."""
        out = Text()
        w = self._w()
        sweep = ((t * 38) % (w + 30)) - 15 if sweep and self.animate and not self.ready else -99
        plain = row.plain.ljust(w)[:w]
        styles = [None] * w
        for span in row.spans:
            for i in range(max(0, span.start), min(w, span.end)):
                styles[i] = span.style
        inked = [x for x, ch in enumerate(plain) if ch != " "]
        lo, hi = (inked[0] - 1, inked[-1] + 1) if inked else (w, -1)  # dots only around what the row shows
        for x, ch in enumerate(plain):
            if ch != " " or lo <= x <= hi:
                out.append(ch, styles[x] or "")
            elif x % 3 == 1:
                near = abs(x - sweep - y * 0.6)
                ink = _mix(C.accent, C.faint, min(1.0, near / 6)) if near < 6 else _mix(C.faint, C.page, 0.45)
                out.append("·", ink)
            else:
                out.append(" ")
        return out

    def _strip(self) -> Text:
        """The status strip on top: name and model on the left, the machine and the time on the right."""
        w = self._w()
        left = Text.assemble(("◆ ", C.accent), ("ZYRNEXA", f"bold {C.text}"), (" · core", C.dim))
        right = Text.assemble((self.host, C.dim), ("  ", ""), (self.clock, C.text))
        run = max(2, w - left.cell_len - right.cell_len - 4)
        return Text.assemble(left, " ", gradient("━" * run, C.accent, C.faint), " ", right, " ")[:w]

    def _facts(self) -> dict[str, str]:
        d = {k: v for k, (v, _) in self.done.items()}
        net = d.get("network", "")
        find = lambda pat, text: (re.search(pat, text) or [None, ""])[1]  # noqa: E731
        return {
            "params": find(r"([\d.,]+M) parameters", net),
            "layers": find(r"(\d+) layers", net),
            "context": find(r"([\d,]+) context", net),
            "vocab": find(r"([\d,]+)", d.get("vocab", "")),
            "weights": d.get("weights", ""),
            "speed": find(r"(\d+) tokens per second", d.get("warm", "")),
        }

    def _panel(self, title: str, rows: list[Text], width: int, right: str = "") -> list[Text]:
        top = Text.assemble(("┏━╸", C.accent), (title, f"bold {C.accent}"), ("╺", C.accent))
        tail = Text.assemble(("╸", C.faint), (right, C.dim), ("╺━┓", C.faint)) if right else Text("━┓", C.faint)
        top.append(gradient("━" * max(0, width - top.cell_len - tail.cell_len), C.accent, C.faint))
        top.append(tail)
        side = _mix(C.accent, C.faint, 0.6)
        body = []
        for r in rows:
            r = r.copy()
            r.truncate(width - 4, overflow="ellipsis", pad=True)
            body.append(Text.assemble(("┃ ", side), r, (" ┃", C.faint)))
        bottom = Text.assemble(("┗", side), gradient("━" * (width - 2), _mix(C.accent, C.faint, 0.6), C.faint), ("┛", C.faint))
        return [top, *body, bottom]

    def _boot(self, width: int) -> list[Text]:
        now = next((k for k, _ in LOAD_STEPS if k not in self.done), None)
        spin = "◐◓◑◒"[int((time.perf_counter() - self.t0) * 8) % 4] if self.animate else "·"
        rows = []
        for key, label in LOAD_STEPS:
            if key in self.done:
                detail, took = self.done[key]
                mark, ink, info, tail = ("✓", C.good), C.text, detail, f"{took:5.2f}s"
            elif key == now:
                mark = ("×", C.warn) if self.failed else (spin, C.accent)
                ink, info, tail = C.warn if self.failed else C.bright, "", ""
            else:
                mark, ink, info, tail = ("·", C.faint), C.faint, "", ""
            room = width - 4 - 2 - 22 - 7
            row = Text.assemble(mark, " ", (f"{label:<22}", ink), (info[:room].ljust(room), C.dim), (f"{tail:>7}", C.faint))
            rows.append(row)
        right = f"{len(self.done)}/{len(LOAD_STEPS)}"
        return self._panel("BOOT SEQUENCE", rows, width, right)

    def _core(self, width: int, t: float) -> list[Text]:
        f = self._facts()

        def typed(value: str, key: str) -> Text:
            if not value:
                return Text("——", C.faint)
            if self.animate and key in self.at:  # a value types itself in once its step is done
                shown = int((t - self.at[key]) / 0.025)
                if shown < len(value):
                    return Text.assemble((value[:max(0, shown)], f"bold {C.bright}"), ("▌", C.accent))
            return Text(value, f"bold {C.text}")

        layers = int(f["layers"] or 12)
        lit = layers if "network" in self.done else 0
        pulse = int(t * 16) % (layers + 4) if self.animate and "network" in self.done and not self.ready else -1
        meter = Text()
        for i in range(layers):
            meter.append("▮", C.bright if i == pulse else C.accent if i < lit else C.faint)
        rows = [
            Text.assemble(("parameters ", C.dim), typed(f["params"], "network")),
            Text.assemble(("layers     ", C.dim), typed(f["layers"], "network"), " ", meter),
            Text.assemble(("context    ", C.dim), typed(f"{f['context']} tokens" if f["context"] else "", "network")),
            Text.assemble(("vocabulary ", C.dim), typed(f"{f['vocab']} pieces" if f["vocab"] else "", "vocab")),
            Text.assemble(("weights    ", C.dim), typed(f"{f['weights']} · fp32" if f["weights"] else "", "weights")),
            Text.assemble(("speed      ", C.dim), typed(f"{f['speed']} tok/s" if f["speed"] else "", "warm"),
                          (" ⚡" if f["speed"] else "", C.accent)),
        ]
        return self._panel("CORE", rows, width, "live" if not self.ready else "online")

    def _top(self, t: float) -> list[Text]:
        """Strip, wordmark, tagline and grid. Once the wordmark has settled these rows never change
        except for the scanning light, so they are built once and only those few dots re-coloured."""
        settled = not self.animate or t >= self.DRAW + 1.0  # (the tagline finishes typing by then)
        if settled and self._still is not None:
            rows = [r.copy() for r in self._still]
        else:
            fx_t = t if not settled else 99.0
            keep, self.animate = self.animate, self.animate and not settled
            rows = [self._strip(), self._grid(Text(), 0, fx_t, sweep=False)]
            rows += [self._grid(row, y + 1, fx_t, sweep=False) for y, row in enumerate(self._logo(fx_t))]
            rows.append(self._grid(self._tagline(fx_t), len(self.art) + 1, fx_t, sweep=False))
            rows.append(self._grid(Text(), len(self.art) + 2, fx_t, sweep=False))
            self.animate = keep
            if settled:
                self._still = [r.copy() for r in rows]
        if self.animate and not self.ready:
            w = self._w()
            sweep = ((t * 38) % (w + 30)) - 15
            for y, row in enumerate(rows[1:], 0):
                plain = row.plain
                for x in range(max(0, int(sweep + y * 0.6) - 6), min(len(plain), int(sweep + y * 0.6) + 7)):
                    if plain[x] == "·" and x % 3 == 1:
                        near = abs(x - sweep - y * 0.6)
                        if near < 6:
                            row.stylize(_mix(C.accent, C.faint, near / 6), x, x + 1)
        return rows

    def _hud(self, t: float) -> Group:
        if self.ready:  # done: the boot log and core panel fold into one summary line
            return Group(*self._top(t), Text(), self._summary())
        return Group(*self._top(t), *self._bottom(t))

    def _summary(self) -> Text:
        w = self._w()
        size = self.done.get("network", ("", 0))[0]
        speed = next(iter(re.findall(r"\d+", self.done.get("warm", ("", 0))[0])), "")
        last = Text.assemble(("✓ ready", f"bold {C.good}"), (f" in {self.took:.1f}s", C.dim),
                             (f"  ·  {size}" if size else "", C.dim),
                             (f"  ·  ⚡ {speed} tok/s" if speed else "", C.accent),
                             ("  ·  ", C.dim), ("ONLINE", f"bold {C.accent}"))
        last.truncate(w)
        return Text.assemble(" " * max(0, (w - last.cell_len) // 2), last)

    def _bottom(self, t: float) -> list[Text]:
        """The two panels and the progress line under the wordmark."""
        w = self._w()
        lines: list[Text] = []
        left_w = (w - 2) * 13 // 20
        boot, core = self._boot(left_w), self._core(w - 2 - left_w, t)
        for a, b in zip(boot, core):
            lines.append(Text.assemble(a, "  ", b))
        done = len(self.done) / len(LOAD_STEPS)
        if self.ready:
            size = self.done.get("network", ("", 0))[0]
            last = Text.assemble(("✓ ready", f"bold {C.good}"), (f" in {self.took:.1f}s", C.dim),
                                 (f"  ·  {size}" if size else "", C.dim), ("  ·  ", C.dim), ("ONLINE", f"bold {C.accent}"))
        else:
            cells = 30
            full = round(cells * done)
            bar = Text()
            for i in range(cells):
                bar.append("▰" if i < full else "▱", _mix(C.accent, C.glow, i / (cells - 1)) if i < full else C.faint)
            now = next((lab for k, lab in LOAD_STEPS if k not in self.done), "")
            last = Text.assemble(bar, (f" {done:4.0%}  ", C.text), ("× " if self.failed else "", C.warn),
                                 (now, C.warn if self.failed else C.dim))
        pad = max(0, (w - last.cell_len) // 2)
        lines.append(Text.assemble(" " * pad, last))
        for ln in lines:
            ln.truncate(w)
        return lines

    def play(self, console: Console, load):
        """Run load(on_step) while drawing. Returns its result, or raises its error."""
        box: dict = {}

        def work():
            try:
                box["result"] = load(self.step)
            except BaseException as err:  # handed to the main thread below
                box["error"] = err

        worker = threading.Thread(target=work, daemon=True)
        sync = console.is_terminal  # the terminal shows each frame only once it is complete: no tearing

        def draw(live: Live) -> None:
            if sync:
                console.file.write("\x1b[?2026h")
            live.refresh()
            if sync:
                console.file.write("\x1b[?2026l")
                console.file.flush()

        with Live(self, console=console, auto_refresh=False) as live:
            worker.start()
            while worker.is_alive() or (self.animate and self.art and time.perf_counter() - self.t0 < self.DRAW):
                draw(live)
                time.sleep(1 / self.FPS)  # the drawing shares the CPU with the loading: keep it light
            self.took = time.perf_counter() - self.t0
            self.animate, self.failed = False, "error" in box
            self.ready = not self.failed
            draw(live)
        if isinstance(console, TapeConsole):
            console.tape.print(self)
        if "error" in box:
            raise box["error"]
        return box["result"]


# ---- frames -------------------------------------------------------------------------------------
def frame_width(console: Console) -> int:
    return max(20, min(console.width - 2, 100))


def frame_edge(width: int, corners: str, left: Text | None = None, right: Text | None = None) -> Text:
    """The top or bottom of a frame, with words set into the line."""
    left, right = left or Text(), right or Text()
    room = width - 6
    if left.cell_len + right.cell_len + 4 > room:
        right = Text()
        left = left.copy()
        left.truncate(max(1, room - 2), overflow="ellipsis")
    parts = [(corners[0], C.accent), ("━", _mix(C.accent, C.faint, 0.5))]
    used = 2
    if left.cell_len:
        parts += [("╸", C.accent), left, ("╺", C.accent)]
        used += left.cell_len + 2
    tail = right.cell_len + 2 if right.cell_len else 0
    run = max(0, width - used - tail - 1)
    half = run // 2
    parts += [gradient("━" * half, _mix(C.accent, C.faint, 0.6), C.faint), gradient("━" * (run - half), C.faint, _mix(C.glow, C.faint, 0.6))]
    if tail:
        parts += [("╸", C.glow), right, ("╺", C.glow)]
    parts += [("━", _mix(C.glow, C.faint, 0.5)), (corners[1], C.glow)]
    return Text.assemble(*parts)


def frame_row(width: int, row: Text) -> Text:
    row = row.copy()
    row.truncate(width - 2, overflow="ellipsis", pad=True)
    return Text.assemble(("┃", _mix(C.accent, C.faint, 0.65)), " ", row, ("┃", _mix(C.glow, C.faint, 0.65)))


class Box:
    """A titled frame to print into: with Box(console, "Stats") as box: box.print(...)"""

    def __init__(self, console: Console, title: str, right: str = ""):
        self.console, self.width = console, frame_width(console)
        self.title, self.right = title, right

    def __enter__(self) -> Box:
        self.console.print(frame_edge(self.width, "┏┓", Text(self.title, f"bold {C.accent}"), Text(self.right, C.dim)),
                           soft_wrap=True)
        return self

    def print(self, what: str | Text = "") -> None:
        t = Text.from_markup(what) if isinstance(what, str) else what
        for part in t.split("\n", allow_blank=True):
            rows = [part] if part.no_wrap else part.wrap(self.console, self.width - 4) or [Text()]
            for row in rows:
                self.console.print(frame_row(self.width, row), soft_wrap=True)

    def __exit__(self, *_) -> None:
        self.console.print(frame_edge(self.width, "┗┛"), soft_wrap=True)


# ---- code colours -------------------------------------------------------------------------------
def _theme() -> PygmentsSyntaxTheme:
    return PygmentsSyntaxTheme(type("Brand", (PygStyle,), {"styles": {
        Token: C.text,  # without a base colour rich falls back to black
        Comment: f"italic {C.dim}", Keyword: C.accent, Operator.Word: C.accent, String: C.good, Number: C.warn,
        Name.Function: C.info, Name.Class: f"bold {C.info}", Name.Decorator: C.info, Name.Builtin.Pseudo: f"italic {C.warn}", Name.Exception: C.warn, Name.Builtin: C.info,
        Keyword.Constant: C.warn, Error: C.text,
    }}))


def lexer_for(filename: str | None):
    opts = dict(stripnl=False, ensurenl=False)
    try:
        return get_lexer_for_filename(filename, **opts) if filename else get_lexer_by_name("python", **opts)
    except ClassNotFound:
        return get_lexer_by_name("text", **opts)


# ---- streaming ----------------------------------------------------------------------------------
class StreamView:
    """Prints an answer as it is written. Finished lines go to the scrollback for good; only the line
    being written and the frame's bottom edge are redrawn. A gold bar marks what the model wrote."""

    def __init__(self, console: Console, stats: Stats, given: str = "", lexer=None, color: str = "",
                 first_line: int | None = None, shade: bool = False, limit: int = 200, title: str = "", hint: bool = True):
        self.hint = hint  # suggest what to do next under the answer
        self.console, self.stats, self.shade = console, stats, shade
        self.theme = _theme()
        self.limit = limit  # the /max setting, for the progress bar
        self.card = lexer is not None
        self.width = frame_width(console)
        self.title = title or (lexer.name.lower() if self.card else "text")
        self.open_rows: list[Text] = []
        self.given, self.text = given, given
        self.lexer, self.color, self.first_line = lexer, color, first_line
        self.done_lines = 0
        self.t0 = time.perf_counter()

    def _styled(self) -> list[Text]:
        if self.lexer is not None:
            t = Syntax("", self.lexer, theme=self.theme, background_color="default").highlight(self.text)
            t.style = ""  # keep only the letters' colours: rich also sets a background, which would patch the card
            t.spans = [Span(s.start, s.end, Style(color=s.style.color, bold=s.style.bold, italic=s.style.italic))
                       for s in t.spans if isinstance(s.style, Style)]
        else:
            t = Text(self.text, self.color)
            t.stylize(C.dim, 0, len(self.given))
        if self.shade:
            start = len(self.given)
            for s in self.stats.steps:
                if s.prob < 0.3:
                    t.stylize(C.faint if s.prob < 0.1 else C.dim, start, len(self.given) + s.end)
                start = len(self.given) + s.end
        return list(t.split("\n", allow_blank=True))

    def _row(self, i: int, line: Text) -> Text:
        """Line i inside the frame, wrapped by hand so that every row keeps its edges."""
        given = i < self.given.count("\n")
        number = f"{(self.first_line or 1) + i:>3} " if self.card else ""
        mark = Text.assemble((number, C.faint if given else C.dim), ("  " if given else "▎ ", C.accent))
        line.expand_tabs(4)
        rows = line.wrap(self.console, max(8, self.width - mark.cell_len - 5)) or [Text()]
        rest = Text.assemble(" " * len(number), mark[len(number):])
        return Text("\n").join(frame_row(self.width, Text.assemble(mark if k == 0 else rest, r))
                               for k, r in enumerate(rows))

    def _header(self) -> Text:
        return frame_edge(self.width, "┏┓", Text(self.title, f"bold {C.accent}"), Text.assemble(("◆ ", C.accent), gradient("ZYRNEXA", C.dim, C.glow)))

    def _status(self) -> Text:
        """The bottom edge while writing: how far along it is."""
        n, secs = self.stats.new_tokens, time.perf_counter() - self.t0
        dots = "◐◓◑◒"[int(secs * 8) % 4]
        if not n:
            return frame_edge(self.width, "┗┛", Text.assemble((dots, C.accent), (" reading your prompt", C.dim)))
        full = min(12, round(12 * n / max(1, self.limit)))
        scan = int(secs * 14) % 16 - 2  # a bright cell runs along the bar
        bar = Text()
        for i in range(12):
            bar.append("▰" if i < full else "▱", C.bright if i == scan else _mix(C.accent, C.glow, i / 11) if i < full else C.faint)
        return frame_edge(self.width, "┗┛", Text.assemble(
            (dots, C.accent), (" writing ", C.dim), bar, (f" {n} tok", C.dim), (f" · {n / max(secs, 1e-6):.0f} tok/s", C.accent)),
            Text("ctrl+c stops", C.dim))

    def __rich__(self) -> Group:
        return Group(*self.open_rows, self._status())

    def _flush(self, live: Live, final: bool = False) -> None:
        lines = self._styled()
        finished = lines if final else lines[:-1]
        # blank lines wait until something follows them, so an answer never ends in empty space
        ready = max((i + 1 for i, ln in enumerate(finished) if ln.plain.strip()), default=0)
        for i in range(self.done_lines, ready):
            live.console.print(self._row(i, lines[i]), soft_wrap=True)
        self.done_lines = max(self.done_lines, ready)
        self.open_rows = [] if final else [self._row(i, lines[i]) for i in range(self.done_lines, len(lines))][-8:]
        if final:
            live.update(Text(), refresh=True)

    def run(self, pieces) -> str:
        self.console.print(self._header(), soft_wrap=True)
        with Live(self, console=self.console, refresh_per_second=20, transient=True) as live:
            try:
                self._flush(live)
                last = time.perf_counter()
                for p in pieces:
                    self.text += p
                    now = time.perf_counter()
                    if "\n" in p or now - last > 0.05:  # re-colouring the whole answer per token would slow it down
                        self._flush(live)
                        last = now
            except KeyboardInterrupt:
                self.stats.stop = "stopped"
            self._flush(live, final=True)
        self.stats.seconds = self.stats.seconds or time.perf_counter() - self.t0
        self._footer()
        return self.text[len(self.given):]

    def _footer(self) -> None:
        """The bottom edge when done: how it ended, then the numbers."""
        st, stop = self.stats, self.stats.stop
        mark, ink = {"end": ("✓", C.good), "stop": ("✓", C.good), "stopped": ("■", C.warn)}.get(stop, ("…", C.accent))
        facts = [f"{st.new_tokens} tokens", f"{st.tok_per_s:.0f} tok/s", f"{st.seconds:.1f}s"]
        if st.steps:
            facts.append(f"{st.sure:.0%} sure")
        right = Text(" · ".join(facts), C.dim)
        if st.accepted:
            right.append(f" · ⚡{st.accepted} ahead", C.accent)
        self.console.print(frame_edge(self.width, "┗┛", Text(f"{mark} {STOP_WORDS.get(stop, stop)}", ink), right),
                           soft_wrap=True)
        if not self.hint:
            return
        self.console.print(Text("  /more goes on · /retry tries again" if stop in ("length", "stopped") else
                                "  /copy · /retry · /pick", C.faint))


# ---- input box ----------------------------------------------------------------------------------
PLACEHOLDER = {
    "code": 'ask for code, or start it: "def is_prime(n):"',
    "text": "start a sentence and ZYRNEXA continues it",
    "chat": "ask a question",
}


def make_prompt(sess, commands: list[tuple[str, str]], history_file: str, console: Console, **kw):
    """The input line: a frame while you type, live settings below, a command menu when you type /."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.application import get_app
    from prompt_toolkit.completion import Completer, Completion, PathCompleter
    from prompt_toolkit.document import Document
    from prompt_toolkit.filters import Condition, is_done
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Dimension, HSplit, VSplit, Window
    from prompt_toolkit.styles import DynamicStyle
    from prompt_toolkit.styles import Style as PromptStyle

    class Commands(Completer):
        paths = PathCompleter(expanduser=True)

        def get_completions(self, doc, event):
            text = doc.text_before_cursor
            if not text.startswith("/"):
                return
            cmd, space, arg = text.partition(" ")
            if not space:
                for usage, what in commands:
                    name = usage.split()[0]
                    if name.startswith(cmd):
                        yield Completion(name, -len(cmd), display=usage, display_meta=what)
            elif cmd in ("/complete", "/save", "/export"):
                yield from self.paths.get_completions(Document(arg), event)
            else:
                for value, what in sess.choices(cmd):
                    if value.startswith(arg):
                        yield Completion(value, -len(arg), display_meta=what)

    keys = KeyBindings()

    @keys.add("s-tab")
    def _(event):
        sess.next_mode()

    @keys.add("c-j")
    @keys.add("escape", "enter")
    def _(event):
        event.current_buffer.insert_text("\n")

    def message():
        return [("class:prompt", " ❯ ")]

    def toolbar():
        width = console.width - 1
        left = [("", "  "), (f"bg:{mode_color(sess.mode)} fg:{C.page} bold", f" {sess.mode} "),
                (C.accent, "  ◆ "), ("", f"{sess.model_name} · temp {sess.s.temperature:g} · max {sess.s.max_new_tokens}")]
        if getattr(sess, "speeds", None):
            left.append((C.accent, f" · ⚡ {sess.speeds[-1][2]:.0f} tok/s"))
        hint = "/ for commands  "
        gap = width - sum(len(t) for _, t in left) - len(hint) - 1
        return left + [("class:hint", " " * gap + hint)] if gap >= 2 else left

    style = DynamicStyle(lambda: PromptStyle.from_dict({
        "frame.border": _mix(C.accent, C.faint, 0.55), "prompt": f"{C.accent} bold", "placeholder": C.faint, "hint": C.faint,
        "bottom-toolbar": f"noreverse {C.dim}", "bottom-toolbar.text": f"noreverse {C.dim}",
        "completion-menu.completion": f"bg:{C.menu} {C.text}",
        "completion-menu.completion.current": f"noreverse bg:{C.accent} {C.page}",
        "completion-menu.meta.completion": f"bg:{C.menu} {C.dim}",
        "completion-menu.meta.completion.current": f"noreverse bg:{C.menu} {C.text}",
        "scrollbar.background": f"bg:{C.menu}", "scrollbar.button": f"bg:{C.faint}",
    }))
    typing_command = Condition(lambda: get_app().current_buffer.text.startswith("/"))
    ps = PromptSession(
        message, history=FileHistory(history_file), completer=Commands(), key_bindings=keys, style=style,
        # the box makes room for the menu only while a /command is typed
        complete_while_typing=typing_command, reserve_space_for_menu=9, show_frame=~is_done, bottom_toolbar=toolbar,
        prompt_continuation=lambda width, n, wrapped: "   ",
        placeholder=lambda: [("class:placeholder", PLACEHOLDER[sess.mode])], **kw)
    for w in ps.layout.find_all_windows():  # otherwise the frame stretches to the bottom of the window
        if getattr(w.content, "buffer", None) is ps.default_buffer:
            w.dont_extend_height = ~typing_command
    # the same middle column as the answers
    ps.layout.container = VSplit([
        Window(width=lambda: Dimension.exact(console.margin()), dont_extend_height=True),
        HSplit([ps.layout.container], width=lambda: Dimension.exact(console.width - 1)),
        Window(dont_extend_height=True),
    ])
    if isinstance(console, TapeConsole):  # a new window width: leave the prompt so the session is redrawn
        app, on_resize = ps.app, ps.app._on_resize

        def resized() -> None:
            if console.resized():
                console.pending = ps.default_buffer.text  # what was typed comes back after the redraw
                app.exit(exception=Resized())
            else:
                on_resize()
        app._on_resize = resized
    return ps


class Resized(Exception):
    """The prompt was left because the window changed width."""
