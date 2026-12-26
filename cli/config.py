"""Settings shared by the app and the engine. No torch here, so the terminal can draw before torch loads."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS = {  # name -> checkpoint path (relative to the ZYRNEXA folder)
    "v6": "work/v6_final/zyrnexa/checkpoints/v6_125m/best.pt",
    "v6-chat": "work/v6_chat/best.pt",
}

LOAD_STEPS = [  # what the engine reports while it loads, in order
    ("engine", "Start the engine"),
    ("weights", "Open the weights"),
    ("vocab", "Load the vocabulary"),
    ("match", "Match it to the model"),
    ("network", "Build the network"),
    ("warm", "Warm up"),
]


@dataclass
class Sampling:
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.95
    repetition_penalty: float = 1.1
    max_new_tokens: int = 200


@dataclass
class Step:
    """One token the model wrote. Percentages are the model's own, before temperature and penalties."""
    word: str
    prob: float
    top: list[tuple[str, float]]  # its five favourites, best first
    end: int                      # length of the answer after this token


@dataclass
class Stats:
    prompt_tokens: int = 0
    new_tokens: int = 0
    seconds: float = 0.0
    stop: str = ""
    steps: list[Step] = field(default_factory=list)
    passes: int = 0    # trips through the model
    guessed: int = 0   # tokens guessed ahead (see Engine._lookup)
    accepted: int = 0  # guesses the model agreed with

    @property
    def tok_per_s(self) -> float:
        return self.new_tokens / self.seconds if self.seconds else 0.0

    @property
    def sure(self) -> float:
        return sum(s.prob for s in self.steps) / len(self.steps) if self.steps else 0.0
