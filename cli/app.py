"""ZYRNEXA in the terminal.

    zyrnexa                      interactive session
    zyrnexa -p "def fib(n):"     one-shot, prints the answer and exits (like `claude -p`)
    zyrnexa -p "..." --mode text

Modes: code  -> plain requests become a code comment the model continues ("# write a fibonacci function")
       text  -> raw text continuation
       chat  -> question/answer (needs the chat-tuned model, /model v6-chat)
"""
from __future__ import annotations

import argparse
import difflib
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.markup import escape  # noqa: E402
from rich.text import Text  # noqa: E402

from cli import extras, store, ui  # noqa: E402
from cli.config import MODELS, ROOT, Sampling, Stats  # noqa: E402  (the engine pulls in torch: loaded later)
from cli.ui import C, THEMES  # noqa: E402

for _stream in (sys.stdout, sys.stderr):  # the logo and bars need UTF-8 whatever the console code page is
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

MODES = {"code": "write or continue code", "text": "continue any text", "chat": "question and answer (chat model only)"}
console = ui.TapeConsole(highlight=False)

HELP_GROUPS = {
    "Answers": [
        ("/retry", "another answer to the same prompt"),
        ("/more", "go on from where the last answer stopped"),
        ("/pick [PROMPT]", "write 3 versions and keep the best one"),
    ],
    "Files": [
        ("/complete FILE[:LINE]", "write code for FILE at LINE, or at its end"),
        ("/insert", "put the /complete result into the file (asks first)"),
        ("/copy", "copy the last answer to the clipboard"),
        ("/save FILE", "save the last answer to a file"),
    ],
    "Settings": [
        ("/mode code|text|chat", "how plain messages are treated"),
        ("/model NAME", "switch model, or list them"),
        ("/temp N", "creativity, 0 = always the same answer"),
        ("/max N", "longest answer in tokens"),
        ("/theme NAME", "change the colours, or list them"),
        ("/confidence on|off", "fade the words it was unsure about"),
    ],
    "Look inside": [
        ("/brain [N]", "the words it considered at each step"),
        ("/stats", "speed, memory and model facts"),
    ],
    "Learn": [
        ("/examples [N]", "prompts to try"),
        ("/start", "the getting-started list"),
        ("/demo", "a tour that runs by itself"),
    ],
    "Session": [
        ("/export [FILE]", "save this session as .html or .png"),
        ("/clear", "forget the chat so far"),
        ("/help", "this list"),
        ("/exit", "quit (or Ctrl+D)"),
    ],
}
HELP = [item for group in HELP_GROUPS.values() for item in group]


@dataclass
class Job:
    """One request and its answer, kept so that it can be retried, continued or inserted."""
    kind: str  # complete, fill or chat
    prompt: str = ""
    suffix: str = ""
    messages: list = field(default_factory=list)
    echo: str = ""  # what is shown above the answer
    title: str = ""  # set into the frame; empty = the language
    language: str | None = None  # file name that decides the colours; "" = plain text
    first_line: int | None = None
    path: Path | None = None  # /complete: the file, its bytes when read, and where the new code goes
    raw: bytes = b""
    cut: int = 0
    answer: str = ""
    stats: Stats = field(default_factory=Stats)

    def pieces(self, engine, s: Sampling, stats: Stats, written: str = "", one_block: bool = False):
        if self.kind == "chat":
            return engine.chat(self.messages, s, stats=stats, written=written)
        if self.kind == "fill":
            return engine.fill(self.prompt, self.suffix, s, stats=stats, written=written)
        # /more after a finished function means "what comes next?", so only an unfinished one stops at its end
        block = one_block and not (written and self.stats.stop == "stop")
        return engine.complete(self.prompt, s, stats=stats, written=written, one_block=block)


def ask_user(question: str) -> str:
    from prompt_toolkit import prompt
    try:
        return prompt(" " * console.margin() + question).strip().lower()
    except (KeyboardInterrupt, EOFError):
        return ""


class Session:
    def __init__(self, model: str = "v6", mode: str = "code", intro: ui.Intro | None = None,
                 settings: dict | None = None):
        """settings: from store.load, for sessions that remember; None keeps nothing."""
        self.settings = settings
        have = settings or store.DEFAULTS
        self.s = Sampling(temperature=have["temp"], max_new_tokens=have["max"])
        self.theme, self.shade = have["theme"], have["fade"]
        self.mode = mode
        self.history: list[tuple[str, str]] = []
        self.job: Job | None = None
        self.speeds: list[tuple[int, float, float]] = []  # tokens, seconds, tokens per second
        self.ahead = [0, 0]  # tokens written, and how many of them were guessed ahead and confirmed
        self.started = time.time()
        self.quiet = False  # during /demo: change nothing on disk
        self.engine = None  # cli.engine.Engine
        self.model_name = ""
        self.load(model, intro)

    @property
    def last(self) -> str:
        return self.job.answer if self.job else ""

    def remember(self, **changes) -> None:
        if self.settings is not None and not self.quiet:
            self.settings.update(changes)
            store.save(self.settings)

    def tick(self, key: str) -> None:
        """Tick an item of the getting-started list."""
        if self.settings is None or self.quiet or key in self.settings["tried"]:
            return
        self.remember(tried=[*self.settings["tried"], key])
        tried = self.settings["tried"]
        then = extras.next_start(tried)
        extras.line(console, ("  ✓ ", C.good), (f"getting started, {len(tried)} of {len(extras.START)}", C.dim),
                    (f" · next: {then}" if then else " · all done, you know it all", C.dim))

    # ---- model ----------------------------------------------------------------------------------
    def load(self, name: str, intro: ui.Intro | None = None) -> bool:
        if name not in MODELS:
            self.error(f"unknown model {name!r} (have: {', '.join(MODELS)})")
            return False
        if not (ROOT / MODELS[name]).exists():
            hint = " (the chat tune has not been trained yet)" if "chat" in name else ""
            self.error(f"model {name} is not on this computer{hint}")
            return False

        def build(on_step):
            from cli.engine import Engine
            return Engine(MODELS[name], on_step=on_step)

        try:
            if intro:
                self.engine = intro.play(console, build)
            elif console.is_terminal:
                with console.status(f"[{C.dim}]waking up {name}...[/]", spinner="dots", spinner_style=C.accent):
                    self.engine = build(lambda key, detail: None)
            else:
                self.engine = build(lambda key, detail: None)
        except Exception as err:  # broken or mismatched files: say so, keep the old model if there is one
            self.error(f"could not load {name}: {err}")
            return False
        self.model_name = name
        return True

    def info(self) -> None:
        """What this model does and the keys to know: a few centred lines, no box."""
        e, w = self.engine, ui.frame_width(console)

        def centred(*parts) -> None:
            t = Text.assemble(*parts)
            t.truncate(w)
            console.print(Text.assemble(" " * max(0, (w - t.cell_len) // 2), t), no_wrap=True)

        console.print()
        if self.mode == "chat":
            centred((f"{self.model_name}  ", C.accent), ("ask me anything", C.text))
        else:
            centred((f"{self.model_name}  ", C.accent), ("start some code or a sentence, I continue it", C.text),
                    ("  · base model, no instructions yet", C.faint))
        keys = [("/examples", "examples"), ("/demo", "tour"), ("/help", "commands"),
                ("shift+tab", "mode"), ("ctrl+j", "new line"), ("ctrl+c", "stop")]
        parts: list = []
        for i, (k, what) in enumerate(keys):
            parts += [("   " if i else "", ""), (k, C.accent), (f" {what}", C.dim)]
        centred(*parts)
        left = extras.next_start(self.settings["tried"]) if self.settings else ""
        if left:
            centred(("next to try: ", C.faint), (left, C.text),
                    (f"  ({len(self.settings['tried'])}/{len(extras.START)}, /start)", C.faint))
        console.print()

    # ---- small talk -----------------------------------------------------------------------------
    def error(self, text: str) -> None:
        console.print(f"  [{C.warn}]{escape(text)}[/]")

    def note(self, text: str) -> None:
        console.print(f"  [{C.dim}]{escape(text)}[/]")

    def choices(self, cmd: str) -> list[tuple[str, str]]:
        """Values the input box offers after a command."""
        if cmd == "/mode":
            return list(MODES.items())
        if cmd == "/model":
            return [(m, "ready" if (ROOT / p).exists() else "not on this computer") for m, p in MODELS.items()]
        if cmd == "/theme":
            return [(name, what) for name, (_, what) in THEMES.items()]
        if cmd == "/confidence":
            return [("on", "unsure words are faded"), ("off", "full colours everywhere")]
        return []

    def next_mode(self) -> None:
        usable = [m for m in MODES if m != "chat" or "chat" in self.model_name]
        self.set_mode(usable[(usable.index(self.mode) + 1) % len(usable)] if self.mode in usable else usable[0])

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.remember(mode=mode)

    def show_choices(self, cmd: str, now: str) -> None:
        with ui.Box(console, cmd[1:].capitalize()) as box:
            for value, what in self.choices(cmd):
                mark, style = ("●", C.accent) if value == now else ("○", C.dim)
                box.print(f"[{style}]{mark} {value:<9}[/] [{C.dim}]{what}[/]")

    # ---- generation -----------------------------------------------------------------------------
    def run(self, job: Job, more: bool = False, hot: bool = False, hint: bool = True) -> None:
        """Write the job's answer to the terminal; Ctrl+C stops early. more: go on from job.answer."""
        written = job.answer if more else ""
        s = replace(self.s, temperature=self.s.temperature or 0.7) if hot else self.s
        st = Stats()
        # piped output keeps the model's raw continuation, as scripts expect
        pieces = job.pieces(self.engine, s, st, written, one_block=console.is_terminal and job.language != "")
        if console.is_terminal:
            echo, first = job.echo, job.first_line
            if more:  # show the last lines again as the starting point
                whole = (job.echo + written).splitlines(keepends=True)
                echo = "".join(whole[-3:])
                first = first + len(whole) - len(whole[-3:]) if first is not None else None
            lexer = None if job.language == "" else ui.lexer_for(job.language)
            color = C.info if job.kind == "chat" else ""
            new = ui.StreamView(console, st, echo, lexer, color, first, self.shade,
                                s.max_new_tokens, job.title, hint).run(pieces)
            if st.stop == "stop":  # the blank lines before the next function are not part of this one
                new = new.rstrip() + "\n" if new.strip() else new
        else:  # piped or redirected: plain text only
            if job.echo and job.path is None:
                console.print(job.echo, end="", markup=False, soft_wrap=True)
            out = []
            try:
                for p in pieces:
                    out.append(p)
                    console.print(p, end="", markup=False, soft_wrap=True)
            except KeyboardInterrupt:
                console.print("\n(stopped)", end="")
            new = "".join(out)
            console.print()
            if st.new_tokens:
                console.print(f"{st.new_tokens} tokens · {st.tok_per_s:.0f} tok/s · {st.stop}")
        job.answer, job.stats = written + new, st
        if st.new_tokens:
            self.speeds.append((st.new_tokens, st.seconds, st.tok_per_s))
            self.ahead[0] += st.new_tokens
            self.ahead[1] += st.accepted

    def make_job(self, text: str) -> Job | None:
        if self.mode == "chat":
            if "chat" not in self.model_name:
                self.error("chat needs a chat-tuned model; this one only continues text. "
                           "Use /model v6-chat once it exists, or /mode code.")
                return None
            return Job("chat", messages=[*self.history, ("user", text)], language="")
        if self.mode == "text":
            return Job("complete", text, echo=text, language="")
        looks_like_code = any(c in text for c in "():=[]{}") or text.lstrip().startswith(("def ", "class ", "import ", "#"))
        if not looks_like_code and len(text.split()) <= 2:
            self.note("tip: I can't chat yet, I continue code. Try a request like \"read a json file and print "
                      "the keys\" or start the code: \"def is_prime(n):\"")
        prompt = text if looks_like_code else f"# {text}\n"
        if not prompt.endswith("\n") and prompt.rstrip().endswith(":"):
            prompt += "\n"
        return Job("complete", prompt, echo=prompt)

    def keep(self, job: Job) -> None:
        """Make job the last answer."""
        self.job = job
        if job.kind == "chat":
            self.history = [*job.messages, ("assistant", job.answer.strip())]

    def ask(self, text: str) -> None:
        job = self.make_job(text)
        if job:
            self.run(job)
            self.keep(job)
            self.tick(self.mode)

    def retry(self) -> None:
        if not self.s.temperature:
            self.note("/temp is 0, which always gives the same answer, so this one uses 0.7")
        job = replace(self.job, answer="")
        self.run(job, hot=True)
        self.keep(job)
        self.tick("retry")

    def pick(self, text: str) -> None:
        base = self.make_job(text) if text else self.job
        if not base:
            if not text:
                self.error("nothing to pick from yet: ask something first, or use /pick PROMPT")
            return
        made: list[Job] = []
        for i in range(1, 4):
            job = replace(base, answer="", title=f"version {i} of 3")
            self.run(job, hot=True, hint=False)
            if job.answer.strip():
                made.append(job)
            else:
                self.note("(empty, skipped)")
                continue
            if job.stats.stop == "stopped":
                break
        if not made:
            return
        surest = max(range(len(made)), key=lambda i: made[i].stats.sure)
        self.note("model was surest about version " + str(surest + 1) + "; that does not make it right")
        reply = ask_user(f"  keep which version? 1-{len(made)}, Enter for {surest + 1} › ")
        n = int(reply) - 1 if reply.isdecimal() and 1 <= int(reply) <= len(made) else surest
        self.keep(replace(made[n], title=base.title))
        self.note(f"kept version {n + 1}: /copy, /save, /more and /insert use it")
        self.tick("pick")

    # ---- files ----------------------------------------------------------------------------------
    def complete_file(self, arg: str) -> None:
        path, _, line = arg.rpartition(":") if ":" in arg and arg.rsplit(":", 1)[1].isdigit() else (arg, "", "")
        p = Path(path).expanduser()
        try:
            raw = p.read_bytes()
        except OSError:
            self.error(f"no such file: {p}")
            return
        # splitlines on bytes breaks only at \n, \r\n and \r, so positions stay exact for /insert
        lines = raw.splitlines(keepends=True)
        n = int(line) if line else len(lines) + 1
        n = max(1, min(n, len(lines) + 1))

        def text(part: list[bytes]) -> str:
            t = b"".join(part).decode("utf-8", errors="replace")
            return t.replace("\r\n", "\n").replace("\r", "\n").removeprefix("\ufeff")

        prefix, suffix = text(lines[:n - 1]), text(lines[n - 1:])
        if not prefix.strip() and not suffix.strip():
            self.error(f"{p.name} is empty; write a first line so there is something to continue")
            return
        before = prefix.split("\n") if prefix else [""]
        near = "\n".join(before[-5:])  # show a little of the file above the new code
        job = Job("fill" if suffix.strip() else "complete", prefix, suffix, echo=near, title=f"{p.name}:{n}", language=p.name,
                  first_line=max(1, len(before) - 4), path=p.resolve(), raw=raw, cut=len(b"".join(lines[:n - 1])))
        self.run(job)
        self.keep(job)
        self.note("/insert puts it in the file, /retry tries again. The file has not been changed.")
        self.tick("complete")

    def insert(self) -> None:
        job = self.job
        if not job or not job.path or not job.answer.strip():
            self.error("nothing to insert: use /complete FILE:LINE first")
            return
        try:
            if job.path.read_bytes() != job.raw:
                self.error(f"{job.path.name} changed since /complete, so I left it alone. Run /complete again.")
                return
            old = job.raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as err:
            self.error(f"cannot edit {job.path.name}: {err}")
            return
        new = job.answer
        if job.cut < len(job.raw) and not new.endswith("\n"):
            new += "\n"
        if b"\r\n" in job.raw:
            new = new.replace("\n", "\r\n")
        data = job.raw[:job.cut] + new.encode("utf-8") + job.raw[job.cut:]
        console.print(f"  [{C.accent}]{escape(extras.short(job.path))}[/]")
        for d in list(difflib.unified_diff(old.splitlines(), data.decode("utf-8").splitlines(), lineterm="", n=2))[2:]:
            style = C.good if d[0] == "+" else C.warn if d[0] == "-" else C.faint if d[0] == "@" else C.dim
            console.print(Text("  " + d.expandtabs(4), style))
        if ask_user("  write this to the file? y/N › ") not in ("y", "yes"):
            self.note("not written")
            return
        try:
            spare = store.folder() / "backup" / f"{time.strftime('%Y%m%d-%H%M%S')}-{job.path.name}"
            spare.parent.mkdir(parents=True, exist_ok=True)
            spare.write_bytes(job.raw)
            if job.path.read_bytes() != job.raw:  # an editor may have saved while the question was open
                self.error(f"{job.path.name} just changed, so I left it alone")
                return
            job.path.write_bytes(data)
        except OSError as err:
            self.error(f"could not write: {err}")
            return
        job.path = None  # a second /insert would put it in twice
        self.note(f"written. The old version is in {extras.short(spare)}")

    def may_write(self, p: Path) -> bool:
        return not p.exists() or ask_user(f"  {p.name} exists. Replace it? y/N › ") in ("y", "yes")

    def save(self, arg: str) -> None:
        p = Path(arg).expanduser()
        if not self.last:
            self.error("nothing to save yet")
        elif self.may_write(p):
            try:
                p.write_text(self.last, encoding="utf-8")
                self.note(f"saved {len(self.last)} chars to {arg}")
            except OSError as err:
                self.error(f"could not save: {err}")

    # ---- commands -------------------------------------------------------------------------------
    def command(self, line: str) -> bool:
        """Handle a /command. Returns False to quit."""
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        if cmd in ("exit", "quit", "q"):
            return False
        if cmd == "help":
            with ui.Box(console, "Commands", "type / for the menu") as box:
                for n, (group, items) in enumerate(HELP_GROUPS.items()):
                    if n:
                        box.print()
                    box.print(f"[bold {C.text}]{group}[/]")
                    for c, d in items:
                        name, _, args = c.partition(" ")
                        extras.line(box, (f"  {name}", C.accent), (f" {args}".ljust(24 - len(name)), C.dim), (d, C.dim))
            self.note("shift+tab next mode · ctrl+j new line · up/down history · ctrl+c stop writing")
        elif cmd == "mode" and arg in ("", *MODES):
            if arg:
                self.set_mode(arg)
            self.show_choices("/mode", self.mode)
        elif cmd == "model" and not arg:
            self.show_choices("/model", self.model_name)
        elif cmd == "model":
            if self.load(arg, ui.Intro(console.width, with_logo=False)):
                self.history.clear()
                self.job = None
                self.info()
        elif cmd == "temp":
            try:
                value = float(arg)
                if value != value:
                    raise ValueError
                self.s.temperature = max(0.0, min(2.0, value))
                self.remember(temp=self.s.temperature)
                self.note(f"temperature: {self.s.temperature:g}")
            except ValueError:
                self.error("usage: /temp 0.7")
        elif cmd == "max":
            try:
                self.s.max_new_tokens = max(1, min(512, int(arg)))
                self.remember(max=self.s.max_new_tokens)
                self.note(f"max tokens: {self.s.max_new_tokens}")
            except ValueError:
                self.error("usage: /max 200")
        elif cmd == "theme" and arg in ("", *THEMES):
            if arg:
                self.theme = arg
                ui.set_theme(arg)
                self.remember(theme=arg)
            self.show_choices("/theme", self.theme)
            if arg:
                self.tick("theme")
        elif cmd == "confidence" and arg in ("", "on", "off"):
            if arg:
                self.shade = arg == "on"
                self.remember(fade=self.shade)
            self.show_choices("/confidence", "on" if self.shade else "off")
        elif cmd in ("retry", "more", "brain") and not (self.job and self.job.stats.steps):
            self.error(f"/{cmd} needs an answer first")
        elif cmd == "retry":
            self.retry()
        elif cmd == "more":
            job = replace(self.job)
            self.run(job, more=True)
            if job.answer.strip() == self.job.answer.strip():
                self.note("it had nothing more to add")
            self.keep(job)
        elif cmd == "brain" and (not arg or arg.isdecimal()):
            extras.brain(console, self.job.stats.steps, max(1, int(arg or 12)))
            self.tick("brain")
        elif cmd == "pick":
            self.pick(arg)
        elif cmd == "complete" and arg:
            self.complete_file(arg)
        elif cmd == "insert":
            self.insert()
        elif cmd == "save" and arg:
            self.save(arg)
        elif cmd == "copy":
            if not self.last:
                self.error("nothing to copy yet")
            elif copy_text(self.last):
                self.note(f"copied {len(self.last)} chars")
            else:
                self.error("no clipboard here, use /save FILE")
        elif cmd == "stats":
            extras.stats(console, self)
        elif cmd == "examples" and not arg:
            extras.examples(console)
        elif cmd == "examples" and arg.isdecimal() and 1 <= int(arg) <= len(extras.EXAMPLES):
            now = self.mode
            self.mode, prompt = extras.EXAMPLES[int(arg) - 1]
            try:
                self.ask(prompt)
            finally:
                self.mode = now
        elif cmd == "start":
            extras.start_list(console, self.settings["tried"] if self.settings else [])
        elif cmd == "demo":
            extras.demo(console, self)
        elif cmd == "export":
            p = Path(arg or time.strftime("zyrnexa-%Y%m%d-%H%M%S.html")).expanduser()
            if self.may_write(p) and extras.export(console, p):
                self.tick("export")
        elif cmd == "clear":
            self.history.clear()
            self.note("chat cleared")
        else:
            self.error(f"unknown or incomplete command: /{cmd} (try /help)")
        return True


def copy_text(text: str) -> bool:
    try:  # clip.exe reads UTF-16
        return subprocess.run(["clip"], input=text.encode("utf-16"), timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def interactive(sess: Session) -> None:
    ps = ui.make_prompt(sess, HELP, str(Path.home() / ".zyrnexa_history"), console)
    sess.info()
    pending = ""
    while True:
        if isinstance(console, ui.TapeConsole) and console.resized():
            console.replay()  # the window changed width during an answer or the intro
        try:
            line = ps.prompt(default=pending).strip()
            pending = ""
        except ui.Resized:
            console.replay()
            pending = console.pending
            continue
        except KeyboardInterrupt:
            pending = ""
            continue
        except EOFError:
            break
        if not line:
            continue
        console.tape.print(Text.assemble((" › ", f"bold {C.accent}"), line.replace("\n", "\n   ")))
        try:
            if line.startswith("/"):
                if not sess.command(line):
                    break
            else:
                sess.ask(line)
        except KeyboardInterrupt:  # Ctrl+C between two steps of a command
            sess.note("stopped")
        console.print()
    extras.goodbye(console, sess)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="zyrnexa", description="ZYRNEXA in the terminal")
    ap.add_argument("-p", "--print", dest="prompt", help="one-shot: answer this and exit")
    ap.add_argument("--mode", choices=["code", "text", "chat"], help="default: code, or your last one")
    ap.add_argument("--model", default="v6", choices=list(MODELS))
    ap.add_argument("--temp", type=float)
    ap.add_argument("--max", type=int)
    ap.add_argument("--no-intro", action="store_true", help="skip the logo animation")
    a = ap.parse_args(argv)
    # one-shot answers ignore the remembered settings, so scripts always behave the same
    settings = store.load(THEMES) if a.prompt is None else None
    intro, give_back = None, lambda: None
    if settings:
        ui.set_theme(settings["theme"])
        give_back = ui.take_over(console)
        # in a tall window the start screen sits a little above the middle
        console.print("\n" * max(0, (console.height - 24) // 3) if console.is_terminal else "")
        roomy = console.is_terminal and console.height >= 16  # a frame taller than the window cannot be redrawn
        intro = ui.Intro(console.width, animate=roomy and not a.no_intro, hud=console.height >= 24 or not console.is_terminal)
    try:
        sess = Session(a.model, a.mode or (settings or store.DEFAULTS)["mode"], intro, settings)
    except KeyboardInterrupt:  # Ctrl+C while loading; the loader thread cannot be joined, so leave at once
        console.print(f"  [{C.dim}]bye[/]")
        give_back()
        sys.stdout.flush()
        os._exit(130)
    if sess.engine is None:
        give_back()
        sys.exit(1)
    if a.temp is not None:
        sess.s.temperature = a.temp
    if a.max is not None:
        sess.s.max_new_tokens = a.max
    if a.prompt is not None:
        sess.ask(a.prompt)
    else:
        try:
            interactive(sess)
        finally:
            give_back()


if __name__ == "__main__":
    main()
