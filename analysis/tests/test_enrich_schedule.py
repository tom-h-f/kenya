"""Unit tests for the pass wiring in the enrich worker."""

import pytest

from kma import enrich


@pytest.fixture
def passes(monkeypatch):
    """Record the flag sets each isolated pass is launched with."""
    seen: list[list[str]] = []
    monkeypatch.setattr(
        enrich, "_subprocess_pass", lambda flags, *a, **k: seen.append(list(flags)) or 0
    )

    def stop(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(enrich.time, "sleep", stop)
    monkeypatch.setattr(enrich.random, "uniform", lambda a, b: 1.0)

    def run(**kw):
        with pytest.raises(KeyboardInterrupt):
            enrich.run_loop(**kw)
        return seen

    return run


def test_incitement_runs_before_hate(passes):
    """`hatespeech._measure_frame` resolves coded_suspect at scoring time and
    writes a non-null False when no NLI row exists, so a post scored before its
    NLI is permanently marked not-coded. Order is the fix, not a preference."""
    launched = passes()
    order = [next(p for p in enrich.PASSES if f"--no-{p}" not in flags) for flags in launched]

    assert order == list(enrich.PASSES)
    assert order.index("incitement") < order.index("hate")


def test_each_pass_disables_every_other_one(passes):
    """Isolation is the peak-memory guard; a missed flag runs two models in one
    process, which is the failure it exists to prevent."""
    for flags in passes():
        enabled = [p for p in enrich.PASSES if f"--no-{p}" not in flags]
        assert len(enabled) == 1, f"{flags} leaves {enabled} enabled"


def test_a_disabled_pass_is_not_launched(passes):
    launched = passes(incitement=False)
    assert not any("--no-incitement" not in f for f in launched)
    assert len(launched) == len(enrich.PASSES) - 1



@pytest.mark.parametrize("value,expected", [
    (None, True), ("1", True), ("", True), ("yes", True),
    ("0", False), ("false", False), (" OFF ", False), ("No", False),
])
def test_incitement_env_knob(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("ENRICH_INCITEMENT", raising=False)
    else:
        monkeypatch.setenv("ENRICH_INCITEMENT", value)
    assert enrich.incitement_enabled() is expected


def test_main_loop_honours_the_knob(monkeypatch):
    seen = {}
    monkeypatch.setenv("ENRICH_INCITEMENT", "0")
    monkeypatch.setattr(enrich, "run_loop", lambda *a, **k: seen.update(k))
    monkeypatch.setattr(enrich.sys, "argv", ["enrich", "--loop"])
    enrich.main()
    assert seen["incitement"] is False
    monkeypatch.delenv("ENRICH_INCITEMENT")
    enrich.main()
    assert seen["incitement"] is True


def test_full_scans_come_first_then_every_interval(monkeypatch):
    """Most cycles look at recent partitions only; a full scan, with its larger
    batch, starts the loop and repeats once per interval."""
    calls = []
    monkeypatch.setattr(
        enrich, "_subprocess_pass",
        lambda flags, limit, batch_size, since_days=None: calls.append((limit, since_days)) or 1,
    )
    now = [0.0]
    enrich.run_loop(
        limit=500, embed=True, classify=False, hate=False, incitement=False,
        recent_days=3, full_every_s=100, full_limit=5000,
        clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + 40), cycles=5,
    )
    assert calls == [(5000, None), (500, 3), (500, 3), (5000, None), (500, 3)]


def test_once_passes_the_window_to_every_pass(monkeypatch):
    seen = {}
    monkeypatch.setattr(enrich, "connect", lambda: None)
    for name, key in [("embed_new", "embedded"), ("classify_new", "labelled")]:
        monkeypatch.setattr(enrich, name, lambda con, key=key, **kw: seen.setdefault(key, kw) and 0)
    enrich.run_once(limit=10, batch_size=8, embed=True, classify=True, hate=False,
                    incitement=False, since_days=3)
    assert seen["embedded"]["since_days"] == 3 and seen["labelled"]["since_days"] == 3
