"""Exercise the staged 2×2 experiment on an offline one-topic archive."""

import json
import sys
from unittest.mock import patch

import pytest

from eval import ablation, online_pair
from eval.judge import DIMENSIONS, evidence_text
from eval.run_bench import _read, _save
from services.reporter import GROUNDED_INSTRUCTIONS
from tests import test_online_pair
from tests.test_online_pair import EXCERPT, QUERIES, TOPIC

providers = test_online_pair.providers


@pytest.fixture
def ablation_setup(providers, monkeypatch, tmp_path):
    """Generate an actual paired archive with fake providers and point argv at it."""
    _, events = providers
    source, out = tmp_path / "pair", tmp_path / "ablation"
    monkeypatch.setattr(sys, "argv", ["pair", "--out", str(source), "--topics", "1"])
    online_pair.main()
    assert events.count("plan") == 1
    events.clear()
    monkeypatch.setattr(sys, "argv", ["ablation", "--source", str(source), "--out", str(out)])
    return source, out


@pytest.fixture
def ablation_archive(ablation_setup):
    """Return a complete archive for offline analyzer tests."""
    _, out = ablation_setup
    ablation.main()
    return out


def _files(folder):
    return {file.name: file.read_bytes() for file in folder.glob("*.json")}


def test_portable_plan_restores_original_bytes_without_paid_calls(ablation_setup, providers):
    source, out = ablation_setup
    _, events = providers
    packed = source / "plans.json"
    plan = source / f"{TOPIC}.plan.json"
    doc = _read(source / "design.json")
    doc["plans"] = {TOPIC: _read(plan)}
    doc["plan_sha256"] = {TOPIC: ablation.digest(plan.read_bytes())}
    _save(packed, doc)
    sys.argv[2] = str(packed)
    sys.argv.append("--check")
    ablation.main()
    assert (out / plan.name).read_bytes() == plan.read_bytes()
    doc["plans"][TOPIC]["tasks"][0]["intent"] = "changed"
    _save(packed, doc)
    with pytest.raises(ValueError, match="invalid or changed plan"):
        ablation.main()
    assert not events


def test_fixed_plan_one_search_two_batches_four_writers_and_blind_judges(
    ablation_setup, providers
):
    source, out = ablation_setup
    original = _files(source)
    client, events = providers
    with (
        patch.object(client, "stream", wraps=client.stream) as stream,
        patch.object(client, "invoke", wraps=client.invoke) as invoke,
    ):
        ablation.main()
    assert _files(source) == original
    plan_key = f"{TOPIC}.plan.json"
    assert (out / plan_key).read_bytes() == original[plan_key]
    design = _read(out / "design.json")
    assert design["plans"] == {TOPIC: ablation.digest(original[plan_key])}
    assert "plan" not in events
    assert sorted(events[:9]) == sorted(
        ("focused", q) for queries in QUERIES.values() for q in queries
    )
    assert events.count("summary") == 6 and events.count("report") == 4
    assert events[-4:] == [("judge", 9)] * 4 and len(events) == 23

    snapshot = _read(out / f"{TOPIC}.search.json")
    assert snapshot["parent"] == design["plans"][TOPIC]
    assert snapshot["search"]["real_calls"] == 9
    assert [r["queries_expanded"] for r in snapshot["timings"]] == list(QUERIES.values())
    assert [s["excerpt"] for t in snapshot["tasks"] for s in t["sources"]] == [EXCERPT] * 9
    assert all(not task["summary"] for task in snapshot["tasks"])
    batches = {}
    for compact, level in ((False, "long"), (True, "short")):
        batch = _read(out / f"{TOPIC}.{level}.json")
        assert batch["compact"] is compact
        assert batch["parent"] == ablation.fingerprint(snapshot)
        assert batch["usage"]["input_tokens"] == 3 * 20
        assert [item["id"] for item in batch["items"]] == list(QUERIES)
        batches[compact] = batch

    # Both levels must affect actual model inputs as well as checkpoint labels.
    messages = [call.args[0] for call in stream.call_args_list]
    summaries = [m[-1].content for m in messages if "任务总结专家" in m[0].content]
    assert sorted(p.count(EXCERPT) for p in summaries) == [0, 0, 0, 3, 3, 3]
    writers = [m for m in messages if "报告撰写" in m[0].content]
    order = design["orders"][TOPIC]
    assert set(order) == set(ablation.FACTORS)
    for name, messages in zip(order, writers, strict=True):
        compact, grounded = ablation.FACTORS[name]
        assert (GROUNDED_INSTRUCTIONS.strip() in messages[0].content) is grounded
        tasks = json.loads(messages[-1].content)["tasks"]
        assert all(("intent" in task) is grounded for task in tasks)
        draft = _read(out / f"{TOPIC}.{name}.json")
        assert draft["parent"] == ablation.fingerprint(batches[compact])
        assert (draft["compact"], draft["grounded"]) == (compact, grounded)
        assert draft["usage"]["input_tokens"] == 30 and not draft["fallback"]
        review = _read(out / f"{TOPIC}.{name}.judge.json")
        assert review["parent"] == ablation.fingerprint(draft)
        assert review["scores"] == dict.fromkeys(DIMENSIONS, 4)
        assert review["usage"]["input_tokens"] == 70

    # The fake writer emits identical reports, so even metadata in system prompts
    # would show up as a difference between the four judge calls.
    prompts = [[m.content for m in call.args[0]] for call in invoke.call_args_list]
    assert prompts == [prompts[0]] * 4
    evidence = evidence_text(snapshot["tasks"], mode="full")
    assert prompts[0][-1] == (
        f"研究主题\n{snapshot['topic']}\n\n网页摘录\n{evidence}\n\n报告\n{draft['report']}"
    )


def test_complete_rerun_never_repeats_provider_calls(ablation_archive, providers):
    _, events = providers
    existing = _files(ablation_archive)
    events.clear()
    ablation.main()
    assert not events and _files(ablation_archive) == existing


def test_resume_after_interrupted_review_reuses_every_draft(ablation_setup, providers):
    _, out = ablation_setup
    client, events = providers
    client.fail_next_judge = True
    with pytest.raises(SystemExit) as error:
        ablation.main()
    assert error.value.code == 1 and events.count("report") == 4
    assert events.count(("judge", 9)) == 1
    saved = _files(out)
    events.clear()
    ablation.main()
    assert events == [("judge", 9)] * 4
    assert saved.items() <= _files(out).items()


@pytest.mark.parametrize("local", [False, True])
def test_changed_plan_refused_before_any_provider_call(ablation_setup, providers, local):
    source, out = ablation_setup
    _, events = providers
    sys.argv.append("--check")
    ablation.main()
    sys.argv.pop()
    path = (out if local else source) / f"{TOPIC}.plan.json"
    plan = _read(path)
    plan["tasks"][0]["title"] = "Altered title"
    _save(path, plan)
    with pytest.raises(ValueError, match="local plan changed" if local else "changed plan"):
        ablation.main()
    assert not events and not (out / f"{TOPIC}.search.json").exists()


def test_changed_evidence_invalidates_cached_summaries(ablation_archive, providers):
    _, events = providers
    events.clear()
    path = ablation_archive / f"{TOPIC}.search.json"
    snapshot = _read(path)
    snapshot["tasks"][0]["sources"][0]["excerpt"] = "Altered evidence"
    _save(path, snapshot)
    with pytest.raises(SystemExit) as error:
        ablation.main()
    assert error.value.code == 1 and not events
