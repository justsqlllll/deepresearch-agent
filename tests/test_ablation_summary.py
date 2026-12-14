"""Offline regression tests for matched contrasts and shared usage accounting."""

import pytest

from config import Configuration
from eval.ablation_summary import effects, summarize
from eval.blind_review import prepare_packets
from eval.judge import DIMENSIONS
from eval.resume_ablation import resume
from eval.run_bench import _read, _save
from tests.test_ablation import (  # noqa: F401
    ablation_archive,
    ablation_setup,
    providers,
)
from tests.test_online_pair import TOPIC


def test_fold_usage_and_count_shared_stages_once(ablation_archive):  # noqa: F811
    rows, stats = summarize(ablation_archive)
    assert len(rows) == 4
    assert {r["tokens"] for r in rows} == {13 + 3 * 22 + 32}
    assert {r["score"] for r in rows} == {4}
    assert len({r["search_sha256"] for r in rows}) == 1
    assert len({r["summary_sha256"] for r in rows}) == 2
    assert stats["actual"]["tavily_calls"] == 9
    assert stats["actual"]["model_calls"] == 6 + 4 + 4
    assert stats["actual"]["tokens"] == 6 * 22 + 4 * 32 + 4 * 72
    assert stats["effects"]["combined"]["score"] == 0
    assert not stats["partial"]


def test_invalid_score_rejected_instead_of_zero_fill(ablation_archive):  # noqa: F811
    file = ablation_archive / f"{TOPIC}.control.judge.json"
    record = _read(file)
    del record["scores"]["coverage"]
    _save(file, record)
    with pytest.raises(ValueError, match="incomplete"):
        summarize(ablation_archive)


def test_blind_packets_never_mix_partial_provider_scores(ablation_archive, providers):  # noqa: F811
    folder = ablation_archive
    root = folder.parent / "blind"
    prepare_packets(folder, root)
    sample = {
        "scores": dict.fromkeys(DIMENSIONS, 3),
        "rationale": dict.fromkeys(DIMENSIONS, "reviewed"),
    }
    _save(root / "1/reviews.json", dict.fromkeys("ABCD", sample))
    (folder / f"{TOPIC}.compact.judge.json").unlink()
    with pytest.raises(FileNotFoundError):
        summarize(folder)
    _, events = providers
    events.clear()
    rows, stats = summarize(folder, blind=root)
    assert {r["score"] for r in rows} == {3}
    assert stats["actual"]["judge_calls"] == 3
    assert not events
    assert resume(folder, Configuration()) == 1
    assert events == [("judge", 9)]
    assert resume(folder, Configuration()) == 0
    assert {r["score"] for r in summarize(folder)[0]} == {4}
    (root / "1/A.md").write_text("edited", encoding="utf-8")
    with pytest.raises(ValueError, match="changed review text"):
        summarize(folder, blind=root)


def test_main_effects_account_for_interaction():
    def metrics(value):
        return dict.fromkeys(["tokens", "stage_seconds", *DIMENSIONS, "score"], value)

    contrasts = effects(
        {
            "control": metrics(100),
            "compact": metrics(65),
            "grounded": metrics(115),
            "both": metrics(70),
        }
    )
    assert contrasts["interaction"]["tokens"] == -10
    assert contrasts["combined"]["tokens"] == -30
    assert contrasts["compact_main"]["tokens"] == -40
    assert contrasts["grounded_main"]["tokens"] == 10
    assert contrasts["grounded_given_compact"]["tokens"] == 5
    assert contrasts["compact_given_grounded"]["tokens"] == -45
