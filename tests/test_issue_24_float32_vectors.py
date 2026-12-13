"""#24: embeddings are stored as float32, when that loses nothing."""

from __future__ import annotations

import json
import math
import random
from array import array

import pytest

from llmtivo import MemoryStore, Mode, Recorder
from llmtivo.codec import decode, encode


def vector(size: int) -> list[float]:
    rng = random.Random(0)
    return array("f", [rng.gauss(0, 0.03) for _ in range(size)]).tolist()


def test_a_vector_takes_less_than_half_the_space():
    made = vector(1536)
    assert len(json.dumps(encode(made))) < len(json.dumps(made)) / 2


@pytest.mark.parametrize(
    "numbers",
    [
        pytest.param(vector(1536), id="float32"),
        pytest.param([0.1] * 20, id="float64"),
        pytest.param([*vector(20), 0.1], id="one-float64"),
        pytest.param([*vector(20), 1e300], id="too-large"),
        pytest.param([*vector(20), math.inf, -math.inf], id="infinite"),
        pytest.param([0.5] * 3, id="few"),
        pytest.param([1.0] * 20, id="whole"),
        pytest.param([1, *vector(20)], id="an-int"),
        pytest.param([True] * 20, id="booleans"),
        pytest.param([], id="empty"),
    ],
)
def test_every_list_of_numbers_comes_back_exactly(numbers):
    back = decode(json.loads(json.dumps(encode(numbers))))
    assert back == numbers
    assert [type(n) for n in back] == [type(n) for n in numbers]


def test_negative_zero_and_nan_survive():
    assert math.copysign(1, decode(encode([-0.0] * 20))[3]) == -1
    assert all(math.isnan(n) for n in decode(json.loads(json.dumps(encode([math.nan] * 20)))))


def test_a_redaction_hook_does_not_touch_the_numbers():
    """It rewrites text. Stored as text, the encoded vector must not be mistaken for some."""
    store, made = MemoryStore(), vector(64)
    ask = {"model": "m", "texts": ["a"]}
    hook = lambda text: text.replace("A", "#").replace("8", "#")
    for mode in (Mode.RECORD, Mode.REPLAY):
        recorder = Recorder(store, "t", mode=mode, redact=hook)
        assert recorder.call(ask, lambda: made) == made
