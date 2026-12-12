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
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.table import Table  # noqa: E402

from cli.engine import MODELS, ROOT, Engine, Sampling, Stats  # noqa: E402

GREEN, DIM = "#3fb950", "#8b949e"
console = Console(highlight=False)

HELP = [
    ("/complete FILE[:LINE]", "write code into FILE at LINE (uses the code before and after), or at the end"),
    ("/mode code|text|chat", "how plain messages are treated (now: {mode})"),
    ("/model NAME", "switch model: " + ", ".join(MODELS)),
    ("/temp N", "creativity, 0 = always the same answer (now: {temp})"),
    ("/max N", "longest answer in tokens (now: {max})"),
    ("/save FILE", "save the last answer to a file"),
    ("/clear", "forget the chat so far"),
    ("/help", "this list"),
    ("/exit", "quit (or Ctrl+D)"),
]


class Session:
    def __init__(self, model: str = "v6", mode: str = "code"):
        self.s = Sampling()
        self.mode = mode
        self.history: list[tuple[str, str]] = []
        self.last = ""
        self.engine: Engine | None = None
        self.model_name = ""
        self.load(model)

    # ---- model ----------------------------------------------------------------------------------
    def load(self, name: str) -> bool:
        if name not in MODELS:
            console.print(f"[red]unknown model {name!r}[/] (have: {', '.join(MODELS)})")
            return False
        if not (ROOT / MODELS[name]).exists():
            hint = " (the chat tune has not been trained yet)" if "chat" in name else ""
            console.print(f"[red]model {name} is not on this computer{hint}[/]")
            return False
        with console.status(f"[{DIM}]loading {name}...[/]", spinner="dots"):
            self.engine = Engine(MODELS[name])
        self.model_name = name
        return True

    def banner(self) -> None:
        e = self.engine
        t = Table.grid(padding=(0, 2))
        t.add_row(f"[bold {GREEN}]>_ ZYRNEXA[/]", f"[{DIM}]built from zero, running on your CPU[/]")
        t.add_row(f"[{DIM}]model[/]", f"{self.model_name}  ·  {e.params / 1e6:.0f}M params  ·  step {e.step:,}")
        t.add_row(f"[{DIM}]mode[/]", f"{self.mode}   [{DIM}]/help for commands[/]")
        console.print(Panel(t, border_style=GREEN, expand=False))
        if self.mode != "chat":
            console.print(f"[{DIM}]Base model: it continues code and text; it does not follow instructions yet.[/]\n")

    # ---- generation -----------------------------------------------------------------------------
    def run(self, pieces, st: Stats, echo: str = "") -> str:
        """Stream pieces to the terminal; Ctrl+C stops early. Returns the generated text."""
        out = []
        if echo:
            console.print(echo, style=DIM, end="")
        try:
            for p in pieces:
                out.append(p)
                console.print(p, style=GREEN if self.mode == "chat" else None, end="", markup=False)
        except KeyboardInterrupt:
            console.print(f"\n[{DIM}](stopped)[/]", end="")
        text = "".join(out)
        console.print()
        if st.new_tokens:
            console.print(f"[{DIM}]{st.new_tokens} tokens · {st.tok_per_s:.0f} tok/s · {st.stop}[/]")
        self.last = text
        return text

    def ask(self, text: str) -> None:
        e, st = self.engine, Stats()
        if self.mode == "chat":
            if "chat" not in self.model_name:
                console.print(f"[yellow]chat needs a chat-tuned model; this one only continues text. "
                              f"Use /model v6-chat once it exists, or /mode code.[/]")
                return
            self.history.append(("user", text))
            answer = self.run(e.chat(self.history, self.s, stats=st), st)
            self.history.append(("assistant", answer.strip()))
        elif self.mode == "code":
            looks_like_code = any(c in text for c in "():=[]{}") or text.lstrip().startswith(("def ", "class ", "import ", "#"))
            if not looks_like_code and len(text.split()) <= 2:
                console.print(f"[{DIM}]tip: I can't chat yet, I continue code. Try a request like "
                              f"\"read a json file and print the keys\" or start the code: \"def is_prime(n):\"[/]")
            prompt = text if looks_like_code else f"# {text}\n"
            if not prompt.endswith("\n") and prompt.rstrip().endswith(":"):
                prompt += "\n"
            self.run(e.complete(prompt, self.s, stats=st), st, echo=prompt)
        else:
            self.run(e.complete(text, self.s, stats=st), st, echo=text)

    def complete_file(self, arg: str) -> None:
        path, _, line = arg.rpartition(":") if ":" in arg and arg.rsplit(":", 1)[1].isdigit() else (arg, "", "")
        p = Path(path).expanduser()
        if not p.is_file():
            console.print(f"[red]no such file: {p}[/]")
            return
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        n = int(line) if line else len(lines) + 1
        n = max(1, min(n, len(lines) + 1))
        prefix, suffix = "".join(lines[:n - 1]), "".join(lines[n - 1:])
        console.print(f"[{DIM}]{p.name}:{n}, {len(prefix)} chars before, {len(suffix)} after[/]")
        st = Stats()
        gen = self.engine.fill(prefix, suffix, self.s, stats=st) if suffix.strip() else \
            self.engine.complete(prefix, self.s, stats=st)
        self.run(gen, st)
        console.print(f"[{DIM}]/save FILE keeps it; the original file was not changed.[/]")

    # ---- commands -------------------------------------------------------------------------------
    def command(self, line: str) -> bool:
        """Handle a /command. Returns False to quit."""
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        if cmd in ("exit", "quit", "q"):
            return False
        if cmd == "help":
            t = Table.grid(padding=(0, 3))
            fill = dict(mode=self.mode, temp=self.s.temperature, max=self.s.max_new_tokens)
            for c, d in HELP:
                t.add_row(f"[{GREEN}]{c}[/]", d.format(**fill))
            console.print(t)
        elif cmd == "mode" and arg in ("code", "text", "chat"):
            self.mode = arg
            console.print(f"[{DIM}]mode: {arg}[/]")
        elif cmd == "model" and arg:
            if self.load(arg):
                self.history.clear()
                self.banner()
        elif cmd == "temp":
            try:
                self.s.temperature = max(0.0, min(2.0, float(arg)))
                console.print(f"[{DIM}]temperature: {self.s.temperature}[/]")
            except ValueError:
                console.print("[red]usage: /temp 0.7[/]")
        elif cmd == "max":
            try:
                self.s.max_new_tokens = max(1, min(512, int(arg)))
                console.print(f"[{DIM}]max tokens: {self.s.max_new_tokens}[/]")
            except ValueError:
                console.print("[red]usage: /max 200[/]")
        elif cmd == "complete" and arg:
            self.complete_file(arg)
        elif cmd == "save" and arg:
            if not self.last:
                console.print("[red]nothing to save yet[/]")
            else:
                Path(arg).expanduser().write_text(self.last, encoding="utf-8")
                console.print(f"[{DIM}]saved {len(self.last)} chars to {arg}[/]")
        elif cmd == "clear":
            self.history.clear()
            console.print(f"[{DIM}]chat cleared[/]")
        else:
            console.print(f"[red]unknown or incomplete command: /{cmd}[/]  (try /help)")
        return True


def interactive(sess: Session) -> None:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.styles import Style

    hist = Path.home() / ".zyrnexa_history"
    words = ["/" + c.split()[0][1:] for c, _ in HELP] + ["code", "text", "chat", *MODELS]
    ps = PromptSession(history=FileHistory(str(hist)), completer=WordCompleter(words, sentence=True),
                       style=Style.from_dict({"prompt": f"{GREEN} bold"}))
    sess.banner()
    while True:
        try:
            line = ps.prompt([("class:prompt", "› ")]).strip()
        except KeyboardInterrupt:
            continue
        except EOFError:
            break
        if not line:
            continue
        if line.startswith("/"):
            if not sess.command(line):
                break
        else:
            sess.ask(line)
        console.print()
    console.print(f"[{DIM}]bye[/]")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="zyrnexa", description="ZYRNEXA in the terminal")
    ap.add_argument("-p", "--print", dest="prompt", help="one-shot: answer this and exit")
    ap.add_argument("--mode", choices=["code", "text", "chat"], default="code")
    ap.add_argument("--model", default="v6", choices=list(MODELS))
    ap.add_argument("--temp", type=float)
    ap.add_argument("--max", type=int)
    a = ap.parse_args(argv)
    sess = Session(a.model, a.mode)
    if a.temp is not None:
        sess.s.temperature = a.temp
    if a.max is not None:
        sess.s.max_new_tokens = a.max
    if a.prompt is not None:
        sess.ask(a.prompt)
    else:
        interactive(sess)


if __name__ == "__main__":
    main()
