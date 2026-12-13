"""How tapes grow, and what recording and replaying them costs.

    uv run python benchmarks/tapes.py

Nothing here calls a model: what is measured is LLMTivo itself, on text the size a model returns.
Read the columns downwards. Doubling the work should roughly double the cost.
"""

from __future__ import annotations

import random
import tempfile
import time
from array import array
from pathlib import Path
from typing import Any

from llmtivo import FileStore, Mode, Recorder

WORDS = [f"{a}{b}" for a in ("lor", "ips", "dol", "sit", "ame", "con") for b in ("em", "um", "or")]


def timed(work: Any) -> float:
    start = time.perf_counter()
    work()
    return time.perf_counter() - start


def agent(recorder: Recorder, turns: int) -> None:
    """An agent loop: every turn sends the whole history, plus 400 new words."""
    rng = random.Random(0)
    history: list[dict[str, str]] = []
    for _ in range(turns):
        history.append({"role": "user", "content": " ".join(rng.choices(WORDS, k=400))})
        answer = " ".join(rng.choices(WORDS, k=40))
        recorder.call({"model": "m", "messages": list(history)}, lambda text=answer: text)
        history.append({"role": "assistant", "content": answer})
    recorder.finish()


def questions(recorder: Recorder, order: list[int]) -> None:
    for n in order:
        recorder.call({"model": "m", "messages": f"question {n}"}, lambda n=n: n)


def vectors(recorder: Recorder, count: int) -> None:
    rng = random.Random(0)
    made = [array("f", [rng.gauss(0, 0.03) for _ in range(1536)]).tolist() for _ in range(count)]
    recorder.call({"model": "m", "texts": ["all"]}, lambda: made)
    recorder.finish()


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        store = FileStore(Path(folder))

        def recorder(name: str, mode: Mode) -> Recorder:
            return Recorder(store, name, mode=mode)

        print("agent loop     turns   raw MB   disk MB   record s   replay s")
        for turns in (50, 100, 200, 400):
            name = f"agent{turns}"
            record = timed(lambda t=turns, n=name: agent(recorder(n, Mode.RECORD), t))
            raw = sum(len(line) for line in store.read_lines(name))
            replay = timed(lambda t=turns, n=name: agent(recorder(n, Mode.REPLAY), t))
            disk = store.size_bytes(name)
            print(f"{turns:20} {raw / 1e6:8.2f} {disk / 1e6:9.3f} {record:10.2f} {replay:10.2f}")

        print("\nlookup         calls   in order s   reversed s")
        for calls in (2000, 4000, 8000):
            questions(recorder(f"q{calls}", Mode.RECORD), list(range(calls)))
            costs = [
                timed(lambda o=o, n=calls: questions(recorder(f"q{n}", Mode.REPLAY), list(o)))
                for o in (range(calls), range(calls - 1, -1, -1))
            ]
            print(f"{calls:20} {costs[0]:12.2f} {costs[1]:12.2f}")

        print("\nembeddings   vectors   disk MB   replay s")
        vectors(recorder("vectors", Mode.RECORD), 500)
        replay = timed(lambda: vectors(recorder("vectors", Mode.REPLAY), 500))
        print(f"{500:20} {store.size_bytes('vectors') / 1e6:9.2f} {replay:10.2f}")


if __name__ == "__main__":
    main()
