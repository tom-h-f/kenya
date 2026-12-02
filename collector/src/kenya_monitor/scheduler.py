from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb

from kenya_monitor import adaptive
from kenya_monitor.accounts import active_count, metrics_cap, sync_accounts
from kenya_monitor.collectors.x import MAX_AGE_DAYS, backfill_windows, build_api, recent_windows
from kenya_monitor.config import (
    ACCOUNT_SYNC_HOURS,
    CENSUS_TIMELINE_ACCOUNTS,
    CENSUS_TIMELINE_LIMIT,
    CENSUS_TIMELINE_STATE_PATH,
    CONTROL_ENABLED,
    CONTROL_EVERY_HOURS,
    CONTROL_STATE_PATH,
    TRENDS_ENABLED,
    TRENDS_EVERY_HOURS,
    CYCLE_COOLDOWN_MAX_S,
    CYCLE_COOLDOWN_MIN_S,
    DEPTH_EVERY_HOURS,
    DEPTH_IN_CYCLE_ENABLED,
    FOLLOW_CRAWL_EVERY_HOURS,
    FOLLOW_CRAWL_MAX_PER_RUN,
    FOLLOW_CRAWL_REFRESH_DAYS,
    FOLLOW_CRAWL_TOP_HATE,
    FRONTIER_OVERSAMPLE,
    FOLLOW_CRAWL_TOP_SUSPICIOUS,
    FOLLOW_FETCH_LIMIT,
    FOLLOW_MAX_ACCOUNTS,
    HATE_MINE_AUTOPROMOTE,
    HATE_SEED_MAX_ACCOUNTS,
    HATE_SEEK_CONCURRENCY,
    HATE_SEEK_ENABLED,
    HATE_SEEK_EVERY_N_CYCLES,
    HATE_SEEK_MAX_TERMS,
    HATE_SEEK_RECENT_DAYS,
    SNOWBALL_LOOKBACK_DAYS,
    SNOWBALL_REFRESH_HOURS,
    HATE_SEEK_WINDOW_LIMIT,
    HATE_TERMS_PATH,
    METRICS_MAX_POSTS_FLOOR,
    METRICS_MAX_POSTS_PER_ACCOUNT,
    SEARCH_BACKFILL_WINDOW_DAYS,
    SEARCH_MIN_FAVES,
    SEARCH_RECENT_DAYS,
    SEARCH_WINDOW_LIMIT,
    STEP_ATTEMPTS_PATH,
    PlatformTargets,
    R2Config,
    load_accounts,
    load_hate_terms,
    load_targets,
)
from kenya_monitor.runner import (
    _load_snowball_state,
    _save_snowball_state,
    build_x_collector,
    census_discovered_handles,
    collect_backfill,
    collect_follows,
    collect_metrics,
    collect_snowball,
    collect_x,
    select_census_objects,
)
from kenya_monitor.storage import Storage

log = logging.getLogger("kenya_monitor")

# Metrics pass defaults (cap computed from pool size at runtime).
METRICS_SINCE_DAYS = 5
METRICS_TOP_PCT = 0.05


def _cycle_estimate_s(cycle: int, started_mono: float, default_s: float = 1800.0) -> float:
    """Mean duration of the cycles that have actually FINISHED, so the hate
    cadence stays "every Nth cycle" in spirit while surviving restarts.

    `cycle` counts the one currently in flight, so dividing by it averages the
    elapsed time over one more cycle than has completed. On cycle 1 that made the
    estimate ~0, clamped to the 60s floor, and the hate steps fired again on the
    very next cycle - over-serving hate work after every redeploy, which is the
    restart sensitivity this function was written to remove, with the sign
    flipped. Fall back to the default until at least one cycle has completed."""
    completed = cycle - 1
    if completed < 1:
        return default_s
    return max(60.0, (time.monotonic() - started_mono) / completed)


def _depth_due(latest_fetch: str | None, every_hours: float, now: datetime | None = None) -> bool:
    """Whether a depth arm is due, read from its OWN ledger.

    Not a cycle counter and not a monotonic timer. `cycle` resets to 0 on every
    restart, which is how the hate steps went 0 executions across a container
    lifetime, and a monotonic deadline dies with the process, so under frequent
    deploys either one can defer a 12-hour pass forever. Both depth ledgers
    already record when the pass last fetched and they outlive the container,
    so the cadence holds across restarts. No ledger means the pass has never
    run, which is due."""
    if not latest_fetch:
        return True
    now = now or datetime.now(timezone.utc)
    return datetime.fromisoformat(latest_fetch) <= now - timedelta(hours=every_hours)


def load_attempts(path: Path | None = None) -> dict[str, str]:
    """When each gated step last STARTED, keyed by step name.

    A step's own ledger records only what it fetched, so a pass that selects
    nothing leaves it untouched and the step is due again next cycle. On pi0
    that was `deep_timelines`: "no candidates" on every cycle of 2026-09-21/22,
    at 25-31 minutes of selection query each time. Recording the start, not the
    finish, also stops a step that fails from retrying every cycle - a 2-hour
    step that raised was the other way a cycle tripled."""
    path = path or STEP_ATTEMPTS_PATH
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def record_attempt(
    name: str, path: Path | None = None, now: datetime | None = None
) -> None:
    """Best effort: a write failure costs a rerun next cycle, never the step."""
    path = path or STEP_ATTEMPTS_PATH
    attempts = load_attempts(path)
    attempts[name] = (now or datetime.now(timezone.utc)).isoformat()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(attempts, indent=2))
        tmp.replace(path)
    except OSError:
        log.warning("could not record %s attempt at %s", name, path)


def _latest(*stamps: str | None) -> str | None:
    present = [s for s in stamps if s]
    return max(present, key=datetime.fromisoformat) if present else None


def _gated(name: str, due, step, *, record: bool = True):
    """Run `step` only if `due()` holds WHEN THE STEP IS REACHED.

    The due checks used to run while the step list was built, at cycle start.
    With a 6.5-hour cycle and a 6-hour control cadence, a pass 4.75 hours old at
    cycle start was skipped and not reconsidered until the next cycle: the
    control arm ran once in the 20 hours after the 2026-09-21 deploy. Checked
    here, a step becomes due as soon as the cycle reaches it."""

    async def run():
        if not due():
            return None
        if record:
            record_attempt(name)
        return await step()

    return run


def _control_due() -> bool:
    from kenya_monitor.control import load_state

    state = load_state(CONTROL_STATE_PATH)
    latest = max((v.get("sampled_at") for v in state.values()), default=None)
    return _depth_due(latest, CONTROL_EVERY_HOURS)


def _trends_due() -> bool:
    from kenya_monitor.trend_discovery import load_state

    return _depth_due(load_state().get("last_run"), TRENDS_EVERY_HOURS)


def _parents_due() -> bool:
    from kenya_monitor.parent_backfill import backfill_summary, load_state

    latest = backfill_summary(load_state())["latest_fetch"]
    return _depth_due(_latest(latest, load_attempts().get("hydrate_parents")), DEPTH_EVERY_HOURS)


def _accounts_due() -> bool:
    from kenya_monitor.deep_timelines import load_state, timeline_summary

    latest = timeline_summary(load_state())["latest_fetch"]
    return _depth_due(_latest(latest, load_attempts().get("deep_timelines")), DEPTH_EVERY_HOURS)


def _follow_crawl_due() -> bool:
    """Daily, from whichever is later: the last crawl the ledger holds or the
    last attempt. The ledger alone would make a run that crawls nothing due
    again next cycle - the `deep_timelines` failure over again."""
    from kenya_monitor.follow_crawl import load_crawl_state

    crawled = _latest(*(e.crawled_at for e in load_crawl_state().values()))
    return _depth_due(
        _latest(crawled, load_attempts().get("follow_crawl")), FOLLOW_CRAWL_EVERY_HOURS
    )


def _adaptive_targets(
    storage: Storage, dry_run: bool = False
) -> tuple[PlatformTargets, list[str], set[str]]:
    """(targets to collect as baseline, promoted account handles, keywords to
    search Kenya-anchored).

    Promoted ACCOUNTS are returned separately because they must not be collected
    into the baseline `timeline` partition: they were selected precisely because
    they look coordinated, so their posts would bias every prevalence measured
    downstream. They are routed to the quarantined `cib_timeline` partition
    instead - the same discipline `hate_expand` already applies.

    Promoted KEYWORDS stay in the baseline search pass: chasing a bursting
    hashtag is a topical widening, not a per-account selection. They are
    returned as a set so the search pass can anchor them to Kenyan discourse -
    unanchored, a globally trending tag pulled its entire global audience into
    the baseline partition."""
    static = load_targets().get("x", PlatformTargets())
    try:
        entries = adaptive.promote(
            storage.con,
            # bursting_hashtags reads 9 days of posts (adaptive.py). Its
            # hatespeech read stays whole: the Kenya gate scores every tagged
            # post in that window, including old posts collected again, whose
            # scores can sit in any older partition. Cluster promotion also
            # takes this view; it is off on pi0, and re-enabling it needs the
            # whole posts view back.
            storage.posts_view(platform="x", since_days=9),
            storage.clusters_view(platform="x"),
            storage.authors_view(platform="x"),
            stories_view=storage.stories_view(platform="x"),
            hatespeech_view=storage.hatespeech_view(platform="x"),
            relevance_view=storage.relevance_view(platform="x"),
            scores_view=storage.coord2_scores_view(platform="x"),
            dry_run=dry_run,
        )
    except Exception:
        log.exception("adaptive promotion failed; using static targets")
        return static, [], set()
    promoted_accounts = [e.value for e in entries if e.kind == "account"]
    keyword_entries = [e for e in entries if e.kind == "keyword"]
    merged = adaptive.merge_targets(static, keyword_entries)
    return merged, promoted_accounts, {e.value.lower() for e in keyword_entries}


async def run_once(
    limit: int, include_backfill: bool = False, keywords: bool = True, accounts: bool = True
) -> dict[str, int]:
    """One post-collection pass: recent day-windows, plus the older backfill windows when
    `include_backfill` is set (scheduled once per day). Targets include the live
    adaptive promotions."""
    storage = Storage(R2Config.from_env())
    collector = await build_x_collector(load_accounts())
    targets, promoted_accounts, anchored_keywords = _adaptive_targets(storage)
    windows = recent_windows(SEARCH_RECENT_DAYS)
    if include_backfill:
        windows += backfill_windows(SEARCH_RECENT_DAYS, SEARCH_BACKFILL_WINDOW_DAYS)
    counts = await collect_x(
        collector,
        storage,
        targets,
        search_windows=windows,
        min_faves=SEARCH_MIN_FAVES,
        window_limit=SEARCH_WINDOW_LIMIT,
        timeline_limit=limit,
        keywords=keywords,
        accounts=accounts,
        anchored_keywords=anchored_keywords,
        anchors=load_hate_terms().anchors.get("wide"),
    )
    if accounts and promoted_accounts:
        # Quarantined: coordination-promoted accounts never enter the baseline
        # denominator (kma.db.TARGETED_TYPES).
        promoted_counts = await collect_x(
            collector,
            storage,
            PlatformTargets(accounts=promoted_accounts),
            search_windows=[],
            min_faves=0,
            window_limit=0,
            timeline_limit=limit,
            keywords=False,
            accounts=True,
            timeline_type="cib_timeline",
        )
        counts.update({k: v for k, v in promoted_counts.items() if k != "authors"})
        counts["authors"] = counts.get("authors", 0) + promoted_counts.get("authors", 0)
    log.info("posts run complete (backfill=%s, %d windows): %s", include_backfill, len(windows), counts)
    return counts


async def run_hate_seek_once(
    terms: list[str] | None = None,
    limit: int = HATE_SEEK_WINDOW_LIMIT,
    max_terms: int = HATE_SEEK_MAX_TERMS,
    recent_days: int = HATE_SEEK_RECENT_DAYS,
) -> dict[str, int]:
    """One hate-seeking search pass over the rotated coded-term register."""
    from kenya_monitor import hate_seek as hs
    from kenya_monitor.runner import collect_hate_seek

    register = load_hate_terms(HATE_TERMS_PATH)
    state = hs.load_state()
    if terms:
        wanted = {t.lower() for t in terms}
        queries = [
            q
            for q in hs.select_terms(register, max_terms=len(register.terms) + 99, max_targets=99)
            if q.term.lower() in wanted
        ]
        if not queries:
            log.warning("hate-seek: no register term matched %s", terms)
            return {}
    else:
        from kenya_monitor import mined_terms as mt

        mined = mt.active(mt.load(), autopromote=HATE_MINE_AUTOPROMOTE)
        queries = hs.select_terms(register, mined=mined, state=state, max_terms=max_terms)
    if not queries:
        return {}
    storage = Storage(R2Config.from_env())
    collector = await build_x_collector(load_accounts())
    counts = await collect_hate_seek(
        collector,
        storage,
        queries,
        register.anchors,
        search_windows=recent_windows(recent_days),
        min_faves=SEARCH_MIN_FAVES,
        window_limit=limit,
        concurrency=HATE_SEEK_CONCURRENCY,
    )
    hs.save_state(hs.mark_searched(queries, state))
    log.info("hate-seek run complete (%d terms): %s", len(queries), counts)
    return counts


def _hate_seed_rows(storage: Storage, n: int) -> list[dict]:
    """Ranked seed rows (handle + evidence), or [] when scores are unusable."""
    from kenya_monitor import hate_signal as hsig

    hate_view = storage.hatespeech_view(platform="x")
    if hsig.scores_are_stale(storage.con, hate_view):
        log.warning("hate scores are stale or missing; no seed rows")
        return []
    return hsig.hate_accounts(
        storage.con, hate_view, storage.posts_view(platform="x"),
        storage.authors_view(platform="x"),
        storage.engagements_view(platform="x"), n=n,
    )


def _hate_seed_handles(storage: Storage, n: int) -> list[str]:
    """Top-N hate-network seeds, falling back to the generic suspicion ranking
    when the enrich worker has stopped writing scores - selecting on stale
    scores would silently freeze the seed set."""
    from kenya_monitor import hate_signal as hsig
    from kenya_monitor.suspicion import top_suspicious_handles

    hate_view = storage.hatespeech_view(platform="x")
    posts_view = storage.posts_view(platform="x")
    authors_view = storage.authors_view(platform="x")
    if hsig.scores_are_stale(storage.con, hate_view):
        log.warning("hate scores are stale or missing; falling back to suspicion ranking")
        return top_suspicious_handles(storage.con, authors_view, posts_view, n=n)
    try:
        handles = hsig.top_hate_seeds(
            storage.con, hate_view, posts_view, authors_view,
            storage.engagements_view(platform="x"), n=n,
        )
    except duckdb.Error:
        # Distinct from the empty case below on purpose: a broken query and an
        # empty cohort are different faults, and reporting the first as the
        # second is what hid a two-week seeding outage.
        log.exception("hate seed ranking failed; falling back to suspicion ranking")
        return top_suspicious_handles(storage.con, authors_view, posts_view, n=n)
    if not handles:
        log.info("no accounts cleared the hate-seed floors; falling back to suspicion ranking")
        return top_suspicious_handles(storage.con, authors_view, posts_view, n=n)
    return handles


async def run_hate_expand_once(
    top_hate: int = HATE_SEED_MAX_ACCOUNTS, timeline_limit: int = 40
) -> dict[str, int]:
    """Expand around the hate seeds: their full timelines plus a toxic-object
    snowball. Timelines are the highest-value pass here - they need no search
    operator and no model, so they recover the coded register that the
    classifier structurally cannot see.

    Everything lands in quarantined partitions. Seeds are never added to
    `targets.accounts`: promoting them into baseline collection would inflate
    their post counts and co-action degree, making them look more coordinated
    next run purely because we watched them harder."""
    from kenya_monitor import hate_frontier as hf

    storage = Storage(R2Config.from_env())
    # Ask for more than we will expand: the frontier drops recently-expanded
    # accounts, so without headroom a stable top-N would leave nothing due.
    ranked = _hate_seed_rows(storage, top_hate * FRONTIER_OVERSAMPLE)
    entries = hf.prune(hf.load())
    batch = hf.select_frontier(ranked, entries, max_accounts=top_hate)
    if not batch:
        # Object census and account expansion are separate concerns. The toxic
        # retweeter census now rides the baseline snowball (run_snowball_once),
        # so a saturated account frontier no longer silently stops it.
        log.info(
            "hate expand: %d ranked seed(s), none due for expansion (%s)",
            len(ranked), hf.summary(entries),
        )
        return {}
    handles = [r["handle"] for r in batch]
    log.info(
        "hate expand: %d/%d ranked seeds due; frontier %s",
        len(batch), len(ranked), hf.summary(entries),
    )
    collector = await build_x_collector(load_accounts())
    counts = await collect_x(
        collector,
        storage,
        PlatformTargets(accounts=handles),
        search_windows=[],
        min_faves=0,
        window_limit=0,
        timeline_limit=timeline_limit,
        keywords=False,
        accounts=True,
        timeline_type="hate_timeline",
    )
    from kenya_monitor import hate_signal as hsig

    objects = hsig.hot_toxic_objects(
        storage.con,
        storage.hatespeech_view(platform="x"),
        storage.posts_view(platform="x"),
        engagements_view=storage.engagements_view(platform="x"),
    )
    if any(objects):
        counts.update(
            await collect_snowball(
                collector, storage, objects=objects, type_prefix="hate_",
                pass_kind="toxic",
            )
        )
    for row in batch:
        entries = hf.record(entries, row, n_posts=int(row.get("n_posts") or 0))
    hf.save(entries)
    counts["seed_accounts"] = len(handles)
    counts.update({f"frontier_{k}": v for k, v in hf.summary(entries).items()})
    log.info("hate expand complete (%d seeds): %s", len(handles), counts)
    return counts


async def run_census_timelines_once(
    accounts: int = CENSUS_TIMELINE_ACCOUNTS,
    timeline_limit: int = CENSUS_TIMELINE_LIMIT,
) -> dict[str, int]:
    """Timelines for a RANDOM sample of census-discovered accounts.

    The retweeter census finds accounts that exist only as retweeter ids. They
    carry `co_retweet` traces and can never carry `co_reply` ones, so the two
    coordination channels observe disjoint populations and corroboration cannot
    be evaluated at all (0 of 49 co_reply accounts appeared in co_retweet on
    2026-08-02). Collecting their posts is the only thing that closes that gap.

    Written to `type=census_timeline`, a TARGETED type: these accounts are
    retweeters of banded objects, not a sample of the population, so they must
    stay out of every prevalence rate. They do enter coordination traces, which
    is the entire point."""
    storage = Storage(R2Config.from_env())
    state = _load_snowball_state(CENSUS_TIMELINE_STATE_PATH)
    handles = census_discovered_handles(
        storage.con,
        storage.engagements_view(platform="x"),
        storage.authors_view(platform="x"),
        storage.posts_view(platform="x"),
        limit=accounts,
        state=state,
    )
    if not handles:
        log.info("census timelines: no candidates")
        return {"census_timeline_accounts": 0}
    # Mark before fetching, not after: an account with no tweets never gains a
    # post row, so if a crash lost the state it would be re-picked forever.
    _save_snowball_state(state, CENSUS_TIMELINE_STATE_PATH)

    collector = await build_x_collector(load_accounts())
    counts = await collect_x(
        collector,
        storage,
        PlatformTargets(keywords=[], accounts=handles),
        search_windows=[],
        min_faves=0,
        window_limit=0,
        timeline_limit=timeline_limit,
        keywords=False,
        accounts=True,
        timeline_type="census_timeline",
        # The point of this pass: without replies these posts carry no
        # in_reply_to_id and generate no co_reply traces at all.
        include_replies=True,
    )
    counts["census_timeline_accounts"] = len(handles)
    log.info("census timelines: %d accounts -> %s", len(handles), counts)
    return counts


async def run_parent_backfill_once(**overrides) -> dict[str, int]:
    """One bounded parent-backfill pass (see parent_backfill.backfill_parents).

    Runs both on demand and, since 2026-09-14, as the last step of a cycle every
    DEPTH_EVERY_HOURS - the backlog is 167,220 ids at one request each, which is
    why it was kept out of the cycle until its cost had been watched, and why it
    is still gated on a wall-clock cadence rather than run every cycle."""
    from kenya_monitor.parent_backfill import backfill_parents

    storage = Storage(R2Config.from_env())
    collector = await build_x_collector(load_accounts())
    return await backfill_parents(collector, storage, **overrides)


async def run_deep_timelines_once(**overrides) -> dict[str, int]:
    """One bounded deep-timeline pass (see deep_timelines.collect_deep_timelines).

    Runs both on demand and, since 2026-09-14, as the last step of a cycle every
    DEPTH_EVERY_HOURS. It was kept out of the cycle for two reasons, and both
    have answers now. Budget: each account is ~10 paginated requests, so this is
    gated on a wall-clock cadence and stays behind every baseline step, which is
    also where the discretionary hate steps sit. Methodology: the pass
    conditions collection on v2's own output, so it wanted to be an explicit
    dated act - but every deepened account is recorded to `deep_timelines/` with
    its pre-treatment state and its posts land in a TARGETED partition, so a
    continuous pass is still dated and attributable, and the 2026-09-14 ranking
    check found deepening makes accounts FALL out of the ranking rather than
    inflating it."""
    from kenya_monitor.deep_timelines import collect_deep_timelines

    storage = Storage(R2Config.from_env())
    collector = await build_x_collector(load_accounts())
    return await collect_deep_timelines(collector, storage, **overrides)


async def run_trends_once(**overrides) -> dict[str, int]:
    """One bounded trend-discovery pass (see trend_discovery.collect_trends).

    In the cycle behind the control arm it reads from: discovery is only as good
    as the sample it discovers in, and a pass that runs before the arm has
    sampled anything new finds the same tags again."""
    from kenya_monitor.trend_discovery import collect_trends

    storage = Storage(R2Config.from_env())
    collector = await build_x_collector(load_accounts())
    return await collect_trends(collector, storage, **overrides)


async def run_control_once(**overrides) -> dict[str, int]:
    """One bounded control-arm pass (see control.collect_control).

    In the cycle from the start, unlike the depth passes: a one-off pass samples
    the last fortnight and nothing else, because X search reaches 14 days. The
    arm is worth something only if it accumulates alongside the collection it is
    the control for."""
    from kenya_monitor.control import collect_control

    storage = Storage(R2Config.from_env())
    collector = await build_x_collector(load_accounts())
    return await collect_control(collector, storage, **overrides)


async def run_snowball_once(**overrides) -> dict[str, int]:
    """One snowball pass over hot objects (see runner.collect_snowball).

    Toxic-ranked objects are merged into the RETWEETER CENSUS only. Engagement
    rows carry no `type` partition (`storage.write_engagements`), so this cannot
    contaminate a prevalence denominator - unlike reply threads, which stay on
    the hate path writing the quarantined `hate_replies`.

    Toxic ids are APPENDED after the baseline ids on purpose. `collect_snowball`
    walks the list in order and flushes every `SNOWBALL_FLUSH_EVERY`, so a
    rate-limit abort truncates the tail - the discretionary work - preserving the
    deliberate baseline-first ordering of the cycle."""
    storage = Storage(R2Config.from_env())
    collector = await build_x_collector(load_accounts())

    stats: dict = {}
    if "objects" not in overrides:
        # Selection happens HERE, so the budget overrides have to be applied
        # here too. Passing them on to `collect_snowball` did nothing: it takes
        # `objects or hot_objects(...)`, and `objects` is always supplied by this
        # branch, so `monitor snowball --top-retweeted N` changed no selection
        # while `stats["top_retweeted"]` still recorded the env value - the run
        # looked correctly parameterised in census_runs/ and was not.
        selection = {
            k: overrides.pop(k)
            for k in ("top_retweeted", "top_conversations")
            if k in overrides
        }
        # Each view covers only the partitions its queries can reach (see
        # `Storage._view`): binding the whole corpus OOM-killed every pass.
        # Hydration's "ever collected / ever censused" reads stay whole.
        from kenya_monitor import hate_signal as hsig

        ttl_days = SNOWBALL_REFRESH_HOURS // 24 + 1
        toxic_days = hsig.TOXIC_LOOKBACK_DAYS + 1
        overrides["objects"] = select_census_objects(
            storage.con,
            storage.posts_view(platform="x", since_days=SNOWBALL_LOOKBACK_DAYS + 1),
            engagements_view=storage.engagements_view(platform="x", since_days=ttl_days),
            replies_view=storage.posts_view(
                platform="x", target_type="replies", since_days=ttl_days
            ),
            hatespeech_view=storage.hatespeech_view(platform="x", since_days=toxic_days),
            known_view=storage.posts_view(platform="x"),
            engagements_ever_view=storage.engagements_view(platform="x"),
            toxic_posts_view=storage.posts_view(platform="x", since_days=toxic_days),
            stats=stats,
            **selection,
        )
    overrides.setdefault("stats", stats)

    counts = await collect_snowball(collector, storage, **overrides)
    log.info("snowball run complete: %s", counts)
    return counts


async def run_follows_once(
    handles: list[str] | None = None,
    limit: int = FOLLOW_FETCH_LIMIT,
    max_accounts: int = FOLLOW_MAX_ACCOUNTS,
    top_suspicious: int | None = None,
    top_hate: int | None = None,
) -> dict[str, int]:
    """Follower/following edges for explicit handles, flagged-cluster members,
    the top-N hate-network seeds, or the top-N most suspicious accounts."""
    from kenya_monitor.suspicion import top_suspicious_handles

    storage = Storage(R2Config.from_env())
    if top_hate:
        handles = _hate_seed_handles(storage, top_hate)
        log.info("follows: selected %d hate-seed accounts (requested top %d)", len(handles), top_hate)
    elif top_suspicious:
        handles = top_suspicious_handles(
            storage.con,
            storage.authors_view(platform="x"),
            storage.posts_view(platform="x"),
            n=top_suspicious,
        )
        log.info("follows: selected %d suspicious accounts (requested top %d)", len(handles), top_suspicious)
    elif handles is None:
        handles = adaptive.cluster_accounts(
            storage.con, storage.clusters_view(platform="x"), storage.authors_view(platform="x")
        )
    handles = handles[:max_accounts]
    if not handles:
        log.info("follows: no accounts to fetch")
        return {"follow_edges": 0}
    collector = await build_x_collector(load_accounts())
    counts = await collect_follows(collector, storage, handles, limit)
    counts["accounts"] = len(handles)
    log.info("follows run complete: %s", counts)
    return counts


async def run_follow_crawl_once(
    seed_handles: list[str] | None = None,
    limit: int = FOLLOW_FETCH_LIMIT,
    max_accounts: int = FOLLOW_CRAWL_MAX_PER_RUN,
    refresh_days: int = FOLLOW_CRAWL_REFRESH_DAYS,
    from_edges: bool = True,
    top_suspicious: int | None = None,
    top_hate: int | None = None,
) -> dict[str, int]:
    """Recursive BFS follow-graph crawl with persisted per-account state."""
    from kenya_monitor.follow_crawl import crawl_follows, crawl_summary, load_crawl_state
    from kenya_monitor.suspicion import top_suspicious_accounts

    storage = Storage(R2Config.from_env())
    seeds = list(seed_handles or [])
    if top_hate:
        seeds.extend(_hate_seed_handles(storage, top_hate))
    seed_accounts: list[tuple[str, str]] = []
    if top_suspicious:
        seed_accounts = top_suspicious_accounts(
            storage.con,
            storage.authors_view(platform="x"),
            storage.posts_view(platform="x"),
            n=top_suspicious,
        )
    collector = await build_x_collector(load_accounts())
    counts = await crawl_follows(
        collector,
        storage,
        seed_handles=seeds,
        seed_accounts=seed_accounts,
        limit=limit,
        max_accounts=max_accounts,
        refresh_days=refresh_days,
        from_edges=from_edges,
    )
    summary = crawl_summary(load_crawl_state())
    counts.update({f"tracked_{k}": v for k, v in summary.items() if isinstance(v, int)})
    log.info("follow crawl run complete: %s", counts)
    return counts


async def run_metrics_once(
    since_days: int = METRICS_SINCE_DAYS,
    top_pct: float = METRICS_TOP_PCT,
    max_posts: int | None = None,
) -> dict[str, int]:
    """One metrics-refresh pass over the top-engagement posts of the recent window."""
    storage = Storage(R2Config.from_env())
    api = build_api()
    await sync_accounts(api, load_accounts())
    n_active = await active_count(api.pool)
    cap = max_posts or metrics_cap(n_active, METRICS_MAX_POSTS_PER_ACCOUNT, METRICS_MAX_POSTS_FLOOR)
    collector = await build_x_collector(load_accounts(), api=api)
    counts = await collect_metrics(
        collector, storage, since_days=since_days, top_pct=top_pct, max_posts=cap
    )
    log.info("metrics run complete (cap=%d, active=%d): %s", cap, n_active, counts)
    return counts


async def run_backfill_once(
    days: int = MAX_AGE_DAYS, window_limit: int = SEARCH_WINDOW_LIMIT
) -> dict[str, int]:
    """One-time deep backfill: daily windows across the last `days` days, to even out the
    historical (pre-fix) temporal coverage."""
    storage = Storage(R2Config.from_env())
    collector = await build_x_collector(load_accounts())
    targets = load_targets().get("x", PlatformTargets())
    windows = recent_windows(days)  # daily granularity across the whole window
    counts = await collect_backfill(
        collector, storage, targets, windows, min_faves=SEARCH_MIN_FAVES, window_limit=window_limit
    )
    log.info("backfill complete: %s", counts)
    return counts


async def _maintain_accounts_loop() -> None:
    """Pool upkeep on its own timer, concurrent with whatever cycle step is
    running.

    `reset_locks()` runs ONCE, at startup. A stale queue lock is an artifact of
    a process that died holding one, so clearing them is a recovery step, not
    routine maintenance - and on the recurring timer it cleared locks for
    accounts that were checked out and in use, letting two coroutines hold the
    same account. The per-account pacer bounds the damage, but the invariant
    twscrape relies on was still broken every six hours for no benefit."""
    first = True
    while True:
        try:
            api = build_api()
            await sync_accounts(api, load_accounts(), relogin_failed=True)
            if first:
                await api.pool.reset_locks()
                log.info("account maintenance: cleared stale queue locks at startup")
        except Exception:
            log.exception("account maintenance failed")
        first = False
        await asyncio.sleep(ACCOUNT_SYNC_HOURS * 3600)


async def run_scheduler(limit: int) -> None:
    """Always-on collection: cycles of posts -> snowball -> metrics -> follow
    crawl run back to back, forever. The throttle is the per-account pacing +
    twscrape's rate-limit rotation (it waits when the whole pool is limited),
    not wall-clock gaps. A short randomized cooldown between cycles keeps the
    cadence organic; a detected volume burst skips it. Backfill windows join
    the first cycle of each UTC day; pool maintenance runs on its own timer."""
    maintenance = asyncio.create_task(_maintain_accounts_loop())
    last_backfill: dict[str, object] = {"date": None}
    cycle = 0
    started_mono = time.monotonic()
    next_hate = started_mono  # fire on the first cycle, then on elapsed time
    try:
        while True:
            cycle += 1
            started = datetime.now(timezone.utc)

            async def _posts() -> None:
                today = datetime.now(timezone.utc).date()
                do_backfill = last_backfill["date"] != today
                await run_once(limit, include_backfill=do_backfill)
                if do_backfill:
                    last_backfill["date"] = today

            # Hate-seeking runs after baseline posts/snowball on purpose: when
            # the account pool hits a rate-limit wall it must hit discretionary
            # work first, never baseline coverage.
            # Wall-clock, not cycle count. `cycle` resets to 0 on every restart,
            # so a cycle-modulo schedule pushed the hate steps back ~3 hours on
            # each redeploy - under frequent deploys they never ran at all
            # (observed: 0 executions across a container lifetime).
            now_mono = time.monotonic()
            hate_due = HATE_SEEK_ENABLED and now_mono >= next_hate
            if hate_due:
                next_hate = now_mono + HATE_SEEK_EVERY_N_CYCLES * _cycle_estimate_s(cycle, started_mono)
            # Written out in order rather than assembled with insert(index).
            # The hate steps used to be spliced in at fixed positions 2 and 3,
            # so adding `census_timelines` after snowball silently pushed them
            # past it - the ordering guarantee above depended on an index that
            # nothing was protecting.
            steps = [
                ("posts", _posts),
                ("snowball", run_snowball_once),
            ]
            # The control arm goes ahead of the discretionary hate steps and
            # behind baseline coverage. A gap in it cannot be filled later - X
            # search reaches 14 days and the horizon closes over an unsampled
            # window permanently - which is not true of anything below it here.
            #
            # Control and trends keep their own ledgers as the record: a pass
            # that runs always writes one, so they need no attempt entry.
            if CONTROL_ENABLED:
                steps.append(("control", _gated("control", _control_due, run_control_once, record=False)))
            # Behind the control arm, never ahead: discovery reads what that
            # pass just collected, and running first would re-find last
            # cycle's tags.
            if TRENDS_ENABLED:
                steps.append(("trends", _gated("trends", _trends_due, run_trends_once, record=False)))
            if hate_due:
                steps += [
                    ("hate_seek", run_hate_seek_once),
                    ("hate_expand", run_hate_expand_once),
                ]
            steps += [
                ("census_timelines", run_census_timelines_once),
                ("metrics", run_metrics_once),
                (
                    "follow_crawl",
                    _gated(
                        "follow_crawl",
                        _follow_crawl_due,
                        lambda: run_follow_crawl_once(
                            top_suspicious=FOLLOW_CRAWL_TOP_SUSPICIOUS,
                            top_hate=FOLLOW_CRAWL_TOP_HATE if HATE_SEEK_ENABLED else None,
                        ),
                    ),
                ),
            ]
            # Depth is the LAST thing in the cycle, after the discretionary
            # hate steps, for the reason that put those after baseline: when
            # the pool hits a rate-limit wall it must hit the work that can
            # wait, never the coverage the whole corpus rests on. Unlike the
            # control arm, a depth pass deferred by a wall is only deferred -
            # its targets are still there next cycle.
            if DEPTH_IN_CYCLE_ENABLED:
                # Two steps rather than one, so an arm that raises does not
                # take the other arm's pass with it.
                steps.append(
                    ("hydrate_parents", _gated("hydrate_parents", _parents_due, run_parent_backfill_once))
                )
                steps.append(
                    ("deep_timelines", _gated("deep_timelines", _accounts_due, run_deep_timelines_once))
                )
            for name, step in steps:
                try:
                    await step()
                except Exception:
                    log.exception("cycle %d: %s step failed", cycle, name)

            bursting, z = False, 0.0
            try:
                storage = Storage(R2Config.from_env())
                bursting, z, _n = adaptive.detect_burst(
                    storage.con, storage.posts_view(platform="x", since_days=3)
                )
            except Exception:
                log.exception("burst check failed")
            cooldown = 0.0 if bursting else random.uniform(CYCLE_COOLDOWN_MIN_S, CYCLE_COOLDOWN_MAX_S)
            elapsed = (datetime.now(timezone.utc) - started).total_seconds()
            log.info(
                "cycle %d done in %.1fmin; %s next cycle in %.0fs (volume z=%.1f)",
                cycle, elapsed / 60,
                "burst -" if bursting else "cooldown,", cooldown, z,
            )
            await asyncio.sleep(cooldown)
    finally:
        maintenance.cancel()
