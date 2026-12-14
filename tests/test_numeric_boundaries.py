"""Reproduce clipped rankings and measurements at the writer's 600-character boundary."""

import pytest

from services.passages import writer_excerpts


@pytest.mark.parametrize(
    "value,cut",
    [("50", 1), ("2021", 2), ("1.68.0", 3), ("10,000", 4), ("33.5%", 4), ("８５％", 2)],
)
@pytest.mark.parametrize("hint", ["", "排名 [T3-S5]"])
def test_prefix_fallback_keeps_whole_value(value, cut, hint):
    text = ("甲" * (600 - cut - 3)) + "排名前" + value + "。原文下一条。" * 4
    source = {"id": "T3-S5", "excerpt": text}
    original = writer_excerpts([source], hint, "focused", protect_numbers=False)[
        "T3-S5"
    ]
    fixed = writer_excerpts([source], hint, "focused")["T3-S5"]
    assert original.endswith(value[:cut])
    assert "排名前" + value in fixed
    assert len(fixed) <= 600 and fixed in text
    assert writer_excerpts([source], hint, "prefix")["T3-S5"] == text[:600]
