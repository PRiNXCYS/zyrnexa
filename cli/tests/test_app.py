"""Commands, checked with a stand-in for the model."""
import io
import json

import pytest

from cli import app, extras, store, ui
from cli.config import Step


class FakeEngine:
    def __init__(self):
        self.calls, self.answers = [], []

    def _write(self, stats, stop="length"):
        text = self.answers.pop(0)
        stats.new_tokens, stats.seconds, stats.stop = 2, 0.1, stop
        stats.steps.append(Step(text, 0.5, [(text, 0.5)], len(text)))
        yield text

    def complete(self, text, s, stats=None, written="", one_block=False):
        self.calls.append(("complete", text + written, s.temperature))
        return self._write(stats)

    def fill(self, prefix, suffix, s, stats=None, written=""):
        self.calls.append(("fill", prefix, suffix, written))
        return self._write(stats)


@pytest.fixture
def sess(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app, "console", ui.TapeConsole(file=io.StringIO(), force_terminal=True, width=100,
                                                      color_system="truecolor", legacy_windows=False, highlight=False))
    monkeypatch.setattr(app.Session, "load", lambda self, name, intro=None: setattr(self, "model_name", name) or True)
    s = app.Session(settings=store.load(ui.THEMES))
    s.engine = FakeEngine()
    yield s
    ui.set_theme("gold")


def seen():
    return app.console.tape.export_text(clear=False)


def test_retry_more_and_pick(sess, monkeypatch):
    sess.engine.answers = ["    one", "    two", " three", "    a\n", "    b\n", "    c\n"]
    sess.ask("def f():")
    sess.s.temperature = 0
    sess.command("/retry")
    assert sess.last == "    two" and sess.engine.calls[-1] == ("complete", "def f():\n", 0.7)
    sess.command("/more")
    assert sess.last == "    two three" and sess.engine.calls[-1][1] == "def f():\n    two"
    monkeypatch.setattr(app, "ask_user", lambda q: "2")
    sess.command("/pick")
    assert sess.last == "    b\n"


@pytest.mark.parametrize("raw,line,expect", [
    (b"def f():\n\nprint(1)\n", 2, b"def f():\n    x\n\nprint(1)\n"),
    ("\ufeffdef f():\r\n\r\nprint('₱')\r\n".encode(), 2, "\ufeffdef f():\r\n    x\r\n\r\nprint('₱')\r\n".encode()),
    (b"a = 1\ndef f():", 3, b"a = 1\ndef f():    x"),
])
def test_insert_keeps_the_rest_of_the_file(sess, tmp_path, monkeypatch, raw, line, expect):
    f = tmp_path / "t.py"
    f.write_bytes(raw)
    sess.engine.answers = ["    x"]
    sess.command(f"/complete {f}:{line}")
    monkeypatch.setattr(app, "ask_user", lambda q: "")
    sess.command("/insert")
    assert f.read_bytes() == raw  # not without a yes
    monkeypatch.setattr(app, "ask_user", lambda q: "y")
    sess.command("/insert")
    assert f.read_bytes() == expect
    assert str(store.folder().parent) not in seen().replace("\n", "")  # no user name in exports
    assert next((store.folder() / "backup").iterdir()).read_bytes() == raw
    sess.command("/insert")
    assert f.read_bytes() == expect  # not twice


def test_insert_leaves_a_changed_file_alone(sess, tmp_path, monkeypatch):
    f = tmp_path / "t.py"
    f.write_bytes(b"def f():\n\nprint(1)\n")
    sess.engine.answers = ["    x"]
    sess.command(f"/complete {f}:2")
    f.write_bytes(b"mine\n")
    monkeypatch.setattr(app, "ask_user", lambda q: "y")
    sess.command("/insert")
    assert f.read_bytes() == b"mine\n"


def test_help_lists_every_command_once():
    names = [usage.split()[0] for usage, _ in app.HELP]
    assert len(names) == len(set(names)) == 22 and {"/mode", "/model", "/export"} <= set(names)


def test_save_asks_before_replacing(sess, tmp_path, monkeypatch):
    sess.engine.answers = ["new"]
    sess.ask("x = 1")
    (tmp_path / "a.py").write_text("old")
    monkeypatch.setattr(app, "ask_user", lambda q: "n")
    sess.command("/save a.py")
    assert (tmp_path / "a.py").read_text() == "old"


def test_settings_are_remembered_and_bad_ones_ignored(sess):
    for c in ("/temp 0.3", "/max 99", "/theme ice", "/mode text", "/confidence off"):
        sess.command(c)
    got = store.load(ui.THEMES)
    assert (got["temp"], got["max"], got["theme"], got["mode"], got["fade"]) == (0.3, 99, "ice", "text", False)
    assert got["tried"] == ["theme"]
    (store.folder() / "settings.json").write_text(json.dumps(
        {"temp": "hot", "max": 9999, "theme": ["x"], "mode": "chat", "tried": 5, "fade": 1}))
    assert store.load(ui.THEMES) == store.DEFAULTS
    (store.folder() / "settings.json").write_text("{broken")
    assert store.load(ui.THEMES) == store.DEFAULTS


def test_demo_changes_nothing_for_good(sess, monkeypatch):
    monkeypatch.setattr(extras.time, "sleep", lambda s: None)
    monkeypatch.setattr(extras, "stats", lambda c, s: None)
    sess.engine.answers = ["    return 1\n", " Asia."]
    before = json.dumps(sess.settings)
    sess.command("/demo")
    assert "End of the demo" in seen() and json.dumps(sess.settings) == before
    assert (sess.mode, sess.theme, sess.s.temperature, sess.s.max_new_tokens) == ("code", "gold", 0.7, 200)


def test_export_page_is_clean(sess, tmp_path):
    sess.engine.answers = ["    return '<b>[red]'\n"]
    sess.ask("def f():")
    sess.command("/export s.html")
    page = (tmp_path / "s.html").read_text(encoding="utf-8")
    assert "&lt;b&gt;" in page and "[red]" in page
    assert "background-color: #ffffff" not in page
    assert "ctrl+c to stop" not in page and "\x1b" not in page  # none of the redrawn frames


@pytest.mark.parametrize("theme", list(ui.THEMES))
def test_every_command_survives_every_theme(sess, theme):
    sess.command(f"/theme {theme}")
    for c in ("/help", "/start", "/examples", "/brain", "/more", "/retry", "/pick", "/insert", "/copy", "/save x",
              "/mode", "/model", "/temp nan", "/max x", "/examples 99", "/nope [red]", "/brain x", "/theme zzz"):
        assert sess.command(c)
    sess.engine.answers = ["return 1"]
    sess.ask("def f():")
    assert sess.command("/brain 3") and not sess.command("/exit")
    extras.goodbye(app.console, sess)
    assert "See you soon" in seen()
