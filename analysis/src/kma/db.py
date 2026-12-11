"""Connect DuckDB to the R2 election dataset and expose convenience relations.

    from kma.db import connect, latest_posts
    con = connect()
    df = latest_posts(con).pl()      # polars DataFrame
    pdf = latest_posts(con).df()     # pandas DataFrame
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
from dotenv import load_dotenv

MONOREPO_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(MONOREPO_ROOT / ".env")

BUCKET = os.getenv("R2_BUCKET", "kenya-monitor-2027")
log = logging.getLogger(__name__)


R2_CREDENTIAL_VARS = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ACCOUNT_ID")


def _r2_credentials() -> list[str]:
    missing = [v for v in R2_CREDENTIAL_VARS if not os.getenv(v)]
    if missing:
        raise RuntimeError(
            f"Missing R2 credentials: {', '.join(missing)}. Expected them in "
            f"{MONOREPO_ROOT / '.env'} (copy .env.example and fill in the R2 "
            "S3 credentials) or in the environment."
        )
    return [os.environ[v] for v in R2_CREDENTIAL_VARS]


# DuckDB defaults to a 30s per-request HTTP timeout. The embeddings backfill
# `kenya_purge_20260716T184314Z.parquet` is a single 298 MB object, which needs
# a sustained 10 MB/s to land inside that; an idle laptop measures 30-35 MB/s,
# so any link contention pushes a whole-corpus read over the edge. 300s holds
# the read open down to 1 MB/s.
HTTP_TIMEOUT_SECONDS = 300
HTTP_RETRIES = 5
# DuckDB sizes its budget from the host's RAM, not the cgroup it runs in. On
# 2026-12-11 `kma.compact` (systemd MemoryMax=8G) grew to 8.1 GB on cloud's
# 15 GiB and the host swapped for two hours until the kernel killed it. Jobs
# that share a host set this so DuckDB spills to disk instead.
MEMORY_LIMIT = os.getenv("KMA_DUCKDB_MEMORY_LIMIT")


def connect() -> duckdb.DuckDBPyConnection:
    """A DuckDB connection with httpfs loaded and an R2 secret configured."""
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"SET http_timeout={HTTP_TIMEOUT_SECONDS}")
    con.execute(f"SET http_retries={HTTP_RETRIES}")
    if MEMORY_LIMIT:
        con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    con.execute(
        "CREATE OR REPLACE SECRET r2 (TYPE r2, KEY_ID ?, SECRET ?, ACCOUNT_ID ?)",
        _r2_credentials(),
    )
    return con


COMPACT_PREFIX = "compact"
#: Kinds `kma.compact` merges per closed day. Readers of these take a day's
#: merged file in place of its run files.
MERGED_KINDS = (
    "posts/",
    "engagements/",
    "authors/",
    "follows/",
    "metrics/",
    "hatespeech/",
    "embeddings/",
    "labels/",
    "incitement/",
)
READ_MERGED = os.getenv("KMA_READ_MERGED", "1").lower() not in {"0", "false", "no", "off"}
LIST_TTL_S = 300
_PARQUET_OPTS = "union_by_name=true, hive_partitioning=true"
_MERGED_KEY = re.compile(rf"^{COMPACT_PREFIX}/(?P<part>.+/dt=[^/]+)/files=(?P<n>\d+)\.parquet$")
_listings: dict[str, tuple[float, list[str]]] = {}
_r2 = None


def _list_keys(prefix: str) -> list[str]:
    global _r2
    hit = _listings.get(prefix)
    if hit and time.monotonic() - hit[0] < LIST_TTL_S:
        return hit[1]
    if _r2 is None:
        import boto3

        _r2 = boto3.client(
            "s3",
            endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )
    keys: list[str] = []
    for page in _r2.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        keys.extend(o["Key"] for o in page.get("Contents", []))
    _listings[prefix] = (time.monotonic(), keys)
    return keys


def resolve_merged(
    pattern: str, raw_keys: list[str], merged_keys: list[str], min_dt: str | None = None
) -> list[str]:
    """The keys a read of `pattern` needs: each day partition's merged file when
    it was built from as many run files as the day holds now, else its run
    files. A day that gained a file after its merge is read raw, never mixed.
    `min_dt` drops day partitions dated before it."""
    match = re.compile("^" + re.escape(pattern).replace(r"\*", "[^/]*") + "$").match
    by_part: dict[str, list[str]] = {}
    for key in raw_keys:
        if match(key) and (min_dt is None or _key_dt(key) >= min_dt):
            by_part.setdefault(key.rsplit("/run=", 1)[0], []).append(key)
    merged: dict[str, tuple[int, str]] = {}
    for key in merged_keys:
        m = _MERGED_KEY.match(key)
        if m:
            merged[m["part"]] = (int(m["n"]), key)
    out: list[str] = []
    for part, files in sorted(by_part.items()):
        n, key = merged.get(part, (0, ""))
        out.extend([key] if n == len(files) else sorted(files))
    return out


def _key_dt(key: str) -> str:
    m = re.search(r"/dt=([^/]+)/", key)
    return m[1] if m else ""


def _source(pattern: str, since_days: int | None = None) -> str:
    """A read_parquet(...) expression over the R2 keys matching `pattern`.

    A `union_by_name` read opens the footer of every matched file whatever the
    query filters on, so its R2 GET count follows the file count. For the
    `MERGED_KINDS` this lists R2 (two listings, cached `LIST_TTL_S`) and reads
    each closed day from its merged file: posts fell from ~12k files to ~1.5k.
    Any listing failure falls back to the plain glob, which reads the same rows.

    `since_days` keeps only day partitions from the last `since_days` days, plus
    one of slack for the session timezone. It narrows which files are opened;
    the query still needs its own predicate for an exact window.
    """
    glob = f"read_parquet('r2://{BUCKET}/{pattern}', {_PARQUET_OPTS})"
    if not READ_MERGED or not pattern.startswith(MERGED_KINDS):
        return glob
    literal = pattern.split("*", 1)[0]
    try:
        min_dt = None
        if since_days is not None:
            min_dt = (datetime.now(timezone.utc).date() - timedelta(days=since_days + 1)).isoformat()
        keys = resolve_merged(
            pattern, _list_keys(literal), _list_keys(f"{COMPACT_PREFIX}/{literal}"), min_dt
        )
    except Exception:
        log.warning("listing %s failed; reading the plain glob", literal, exc_info=True)
        return glob
    if not keys:
        return glob
    paths = ", ".join(f"'r2://{BUCKET}/{k}'" for k in keys)
    return f"read_parquet([{paths}], {_PARQUET_OPTS})"


def posts_source(platform: str = "*", type: str = "*", since_days: int | None = None) -> str:
    """A read_parquet(...) expression usable directly in SQL FROM clauses."""
    return _source(f"posts/platform={platform}/type={type}/dt=*/run=*.parquet", since_days)


# Collection provenance. Baseline partitions sample the discourse; targeted ones
# chase hate speech and coordination, so they oversample the toxic tail by
# construction. Any prevalence or rate measurement must scope to `baseline`.
BASELINE_TYPES = ("search", "timeline", "replies", "hydrated")
TARGETED_TYPES = (
    "hate_search",
    "hate_target_search",
    "hate_timeline",
    "hate_replies",
    "hate_hydrated",
    "cib_timeline",
    # Timelines of accounts discovered by the retweeter census, sampled at
    # RANDOM rather than by cluster membership. Targeted, so it stays out of
    # every prevalence rate: census-discovered accounts are retweeters of
    # banded objects, not a sample of the population. It does feed coordination
    # traces, which is the point - see `coordination.corroborate`.
    "census_timeline",
    # Retweet parents backfilled by `monitor hydrate-parents`, selected by how
    # many amplifiers we already hold. Targeted, and NOT the baseline
    # `hydrated` type it would otherwise belong to: 167,220 of 228,272 distinct
    # retweeted objects were missing, and writing that many rows into a
    # baseline partition would shift the corpus composition further than the
    # 2026-08-06 conversation widening did - the change that made the raw
    # toxicity series unpublishable by moving the mix from 70.7% search / 12.1%
    # replies to 14.3% / 72.6% while replies carry 3.2x the hate rate.
    #
    # Selection is conditioned on in-corpus amplifier count, so these are
    # objects chosen for looking coordination-relevant, which is the same
    # reason `census_timeline` is targeted. Coordination reads every type, so
    # `fast_retweet` and the co-retweet entities still gain their originals.
    "parent_backfill",
    # Per-account histories fetched by `monitor deep-timelines`, at ~200 posts
    # per account with no 14-day cutoff. Targeted, and NOT the baseline
    # `timeline` type it would otherwise belong to: 75.9% of the corpus's
    # 331,138 authors have exactly one post and the mean is 3.2, so one
    # deep-timelined account contributes more rows than a typical baseline day
    # contributes for its whole author population. In `type=timeline` a bulk
    # pass would move the baseline composition much further than the 2026-08-06
    # conversation widening did - the change that made the raw toxicity series
    # unpublishable by moving the mix from 70.7% search / 12.1% replies to
    # 14.3% / 72.6% while replies carry 3.2x the hate rate.
    #
    # Selection is conditioned on v2 centrality, so these are accounts chosen
    # for looking coordinated, the same reason `census_timeline` is targeted -
    # and it goes further here, because collecting an account's history raises
    # its own future centrality. The partition keeps the rows out of every
    # prevalence denominator; it does NOT fix that ranking artefact. Any v2
    # re-run after a bulk pass must report whether deep-timelined accounts rose
    # in rank, joining `deep_timelines/` on `user_id`.
    "deep_timeline",
    # Posts collected for a hashtag that trend discovery found emerging in the
    # control arm (`kenya_monitor.trend_discovery`). Targeted: the tag was
    # chosen because it was rising, so these posts oversample whatever is being
    # pushed right now, which is the point and also why they can never sit in a
    # prevalence denominator. The control arm stays the denominator; this is
    # what it points at.
    "trend",
)
# The control arm (`kenya_monitor.control`): windows of time sampled at random
# from a pre-registered frame, censused whole. In NEITHER of the two scopes
# above, and that is the whole point. Not baseline, because unioning it into the
# existing denominator would repeat the 2026-08-06 composition break that made
# the raw toxicity series unpublishable. Not targeted, because nothing about a
# post decides whether it is collected except the minute it was posted in -
# which is the only reason a rate computed over it has a denominator at all.
CONTROL_TYPES = ("control",)
KNOWN_TYPES = BASELINE_TYPES + TARGETED_TYPES + CONTROL_TYPES
# `all` is every post the monitor collected FOR ITSELF - baseline plus targeted,
# exactly what it meant before the control arm existed. Adding a partition must
# not change what an existing number means, so the control arm is reachable only
# by naming it.
SCOPES = ("all", "baseline", "targeted", "control")
_SCOPE_TYPES = {
    "all": BASELINE_TYPES + TARGETED_TYPES,
    "baseline": BASELINE_TYPES,
    "targeted": TARGETED_TYPES,
    "control": CONTROL_TYPES,
}


# The curated target list lives on the collector side. Read as DATA, not code -
# the analysis project takes no dependency on `kenya_monitor`.
CURATED_TARGETS_PATH = MONOREPO_ROOT / "collector" / "config" / "targets.yaml"


def curated_handles(path: Path | None = None, platform: str = "x") -> set[str]:
    """Lowercased handles the collector tracks deliberately (`targets.yaml`).

    Used to repair a historical misclassification: until 2026-08-01 the accounts
    pass wrote BOTH curated targets and coordination-promoted accounts into
    `type=timeline`, a baseline partition. Promoted accounts are selected for
    looking coordinated, so their timelines are targeted collection and do not
    belong in a prevalence denominator. The leak is a FIXED historical set - the
    collector stopped writing it on 2026-08-01 - so its share shrinks as the
    corpus grows: 41,595 posts / 6.7% when first measured, 4,312 posts / 1.10%
    of the baseline denominator on 2026-08-13.

    Returns an empty set when the file is unavailable, which disables the
    correction rather than silently dropping data - see `leak_corrected()`.
    """
    import yaml

    try:
        raw = yaml.safe_load((path or CURATED_TARGETS_PATH).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return set()
    return {h.strip().lower() for h in (raw.get(platform) or {}).get("accounts") or []}


def leak_corrected(path: Path | None = None) -> bool:
    """Whether the timeline-leak correction can be applied. Publish this: a rate
    computed without it carries a known contamination (1.10% of the baseline
    denominator as of 2026-08-13; see `curated_handles`)."""
    return bool(curated_handles(path))


def effective_type_expr(
    curated: set[str] | None = None, col: str = "first_type", handle_col: str = "author_handle"
) -> str:
    """`first_type`, with pre-2026-08-01 promoted-account timelines reclassified
    to `cib_timeline`.

    A reclassification rather than an exclusion, so `baseline` and `targeted`
    stay complementary and every post still lands in exactly one scope. Only
    `timeline` is affected: it is the sole baseline partition the accounts pass
    ever wrote to."""
    curated = curated_handles() if curated is None else curated
    if not curated:
        return col
    return f"""CASE
        WHEN {col} = 'timeline' AND lower({handle_col}) NOT IN ({_sql_list(sorted(curated))})
            THEN 'cib_timeline'
        ELSE {col}
    END"""


def _sql_list(values) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def first_seen_types_cte(platform: str = "*", name: str = "_first_seen") -> str:
    """A CTE body mapping platform_post_id -> the partition that FIRST surfaced it.

    Prevalence must scope on this, never on the latest row's `type`. `latest_*`
    keeps the newest `collected_at`, so a post first found by a baseline search
    and later re-collected by a targeted one has its `type` flipped - and it is
    by construction a post the targeted query matched, i.e. the toxic tail.
    Scoping on the latest row would quietly drain those posts out of the
    baseline denominator and read as a falling trend.
    """
    return f"""{name} AS (
        SELECT platform, platform_post_id,
               min_by(type, collected_at) AS first_type,
               min(collected_at)          AS first_collected_at
        FROM {posts_source(platform)}
        GROUP BY platform, platform_post_id
    )"""


def scope_predicate(scope: str = "baseline", col: str = "first_type") -> str:
    """A SQL predicate selecting one collection scope by first-seen type.

    An unrecognised type raises rather than falling into a bucket: a future
    partition must not be able to silently pollute the baseline denominator,
    nor to vanish from both scopes.
    """
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r} (expected one of {SCOPES})")
    wanted = _SCOPE_TYPES[scope]
    other = tuple(t for t in KNOWN_TYPES if t not in wanted)
    return f"""CASE
        WHEN {col} IN ({_sql_list(wanted)}) THEN TRUE
        WHEN {col} IN ({_sql_list(other)}) THEN FALSE
        ELSE error('unknown post type ' || coalesce({col}, 'NULL')
                   || ' - add it to kma.db.BASELINE_TYPES, TARGETED_TYPES '
                   || 'or CONTROL_TYPES')
    END"""


@dataclass(frozen=True)
class ScopedPosts:
    """A scope-filtered posts CTE, and whether the leak correction is inside it.

    `applied` is derived from the SQL that was actually generated, not from
    whether `targets.yaml` happens to be readable. Publishing
    `leak_corrected: true` next to a query that never applied
    `effective_type_expr` is a false provenance claim, and that is exactly what
    the dashboard did: `build_meta` called `leak_corrected()` while
    `_toxicity_frame` hand-rolled its scoping without the reclassification.
    """

    cte: str
    name: str
    applied: bool


def scoped_posts_cte(
    platform: str = "*",
    scope: str = "baseline",
    name: str = "_scoped",
    type: str = "*",
    curated: set[str] | None = None,
) -> ScopedPosts:
    """The one way to spell "posts in this collection scope".

    Combines the three pieces that must always travel together -
    `first_seen_types_cte` (scope on FIRST-seen type, never the latest row's),
    `effective_type_expr` (reclassify leaked promoted-account timelines) and
    `scope_predicate` (fail closed on an unknown partition) - and dedups to the
    latest snapshot per post.

    Before this existed, `effective_type_expr` had exactly one caller
    (`latest_posts`), so every hand-rolled scoping query silently skipped the
    leak correction while still reporting itself as corrected.
    """
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r} (expected one of {SCOPES})")
    curated = curated_handles() if curated is None else curated
    eff = effective_type_expr(curated, col="fs.first_type", handle_col="p.author_handle")
    # `_first_seen` scans every partition on purpose - first-seen type is only
    # correct if nothing is filtered out before the min_by. Only the outer select
    # narrows to `type`.
    cte = f"""{first_seen_types_cte(platform, "_first_seen")},
    {name} AS (
        SELECT p.*, fs.first_collected_at, {eff} AS first_type
        FROM {posts_source(platform, type)} p
        JOIN _first_seen fs USING (platform, platform_post_id)
        WHERE {scope_predicate(scope, eff)}
        QUALIFY row_number() OVER (
            PARTITION BY platform, platform_post_id ORDER BY collected_at DESC
        ) = 1
    )"""
    return ScopedPosts(cte=cte, name=name, applied=bool(curated))


def posts(con: duckdb.DuckDBPyConnection, platform: str = "*", type: str = "*"):
    """All collected post rows (every engagement snapshot, not deduped)."""
    return con.sql(f"SELECT * FROM {posts_source(platform, type)}")


def latest_posts(
    con: duckdb.DuckDBPyConnection,
    platform: str = "*",
    type: str = "*",
    scope: str = "all",
):
    """One row per post: its most recently collected state.

    `scope` filters by collection provenance - "baseline" for any prevalence or
    rate measurement, "targeted" to inspect what the hate/CIB passes pulled,
    "all" (default) for the whole corpus. See `first_seen_types_cte`.
    """
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r} (expected one of {SCOPES})")
    if scope == "all":
        return con.sql(
            f"""
            SELECT * FROM {posts_source(platform, type)}
            QUALIFY row_number() OVER (
                PARTITION BY platform, platform_post_id ORDER BY collected_at DESC
            ) = 1
            """
        )
    scoped = scoped_posts_cte(platform, scope, name="_scoped", type=type)
    return con.sql(f"WITH {scoped.cte} SELECT * FROM {scoped.name}")


def prefix_readable(con: duckdb.DuckDBPyConnection, source: str) -> bool:
    """Can this `read_parquet(...)` expression be resolved at all?

    A hive-partitioned glob matching ZERO files raises `IOException` rather than
    returning an empty relation, and inside a CTE that failure happens at
    resolution - before any LEFT JOIN can absorb it. So a prefix no pass has
    written yet takes down the whole query rather than contributing no rows.

    That is a live transitional state, not a hypothetical: `incitement/` is
    written by a pass that only just entered the enrich loop, so any host
    running the previous image has `hatespeech/` populated and `incitement/`
    absent."""
    try:
        con.sql(f"SELECT 1 FROM {source} LIMIT 1").fetchall()
        return True
    except duckdb.Error:
        return False


def _prefix_absent(exc: duckdb.Error) -> bool:
    """True when `exc` means the scored prefix has no files or no such table
    yet, as opposed to a read that failed."""
    return isinstance(exc, duckdb.CatalogException) or "No files found" in str(exc)


def drop_scored(
    con: duckdb.DuckDBPyConnection, frame: pd.DataFrame, scored_source: str
) -> pd.DataFrame:
    """`frame` without the posts `scored_source` now holds.

    A pass reads its pending set, then spends minutes in a model before it
    writes. Another writer (the GPU backlog run, a second worker) can score the
    same posts in that gap. Calling this just before the write shrinks the gap
    from the inference time to one listing. It is not a lock: readers still
    take the latest row per post."""
    if frame.empty:
        return frame
    try:
        done = con.sql(
            f"SELECT DISTINCT platform_post_id FROM {scored_source}"
        ).df()["platform_post_id"]
    except duckdb.Error as exc:
        if _prefix_absent(exc):
            return frame
        raise
    return frame[~frame["platform_post_id"].isin(set(done))].reset_index(drop=True)


def pending_posts(
    con: duckdb.DuckDBPyConnection,
    scored_source: str | None,
    platform: str = "*",
    limit: int | None = None,
    columns: str = "platform_post_id, text",
    priority_sql: str | None = None,
    since_days: int | None = None,
):
    """Posts with text that `scored_source` has not covered yet, NEWEST FIRST.

    Every enrichment pass needs this and each had its own copy, all of the same
    shape: pull the entire deduped corpus into pandas, pull the entire scored-id
    set into pandas, anti-join in Python, then `.head(limit)`. That materialises
    two full-corpus frames per pass and applies the cap in arbitrary Parquet
    order, so freshly collected posts were not prioritised - they were scored
    whenever the scan happened to reach them.

    Pushing the anti-join into DuckDB lets it stream instead, and the explicit
    ordering means a bounded pass always takes the newest work.

    `priority_sql` is a boolean expression ordered ahead of recency, for a pass
    whose budget should go somewhere other than "newest". It is applied in SQL
    so it survives the LIMIT - sorting after a cap would only reorder work
    already chosen.

    Not windowed by default. A window bounds the scan, but on its own it would
    permanently strand everything older - and the backlog is real (438,103
    posts unscored by the incitement pass as of 2026-08-13). `since_days` reads
    only recent partitions; the enrich loop pairs it with periodic full passes
    (`kma.enrich`), so history is still reached.
    """
    anti = ""
    if scored_source is not None:
        try:
            con.sql(f"SELECT 1 FROM {scored_source} LIMIT 1").fetchall()
            anti = f"""
              AND NOT EXISTS (
                  SELECT 1 FROM {scored_source} s
                  WHERE s.platform_post_id = p.platform_post_id
              )"""
        except duckdb.Error as exc:
            if not _prefix_absent(exc):
                # A transient read failure is not "nothing scored yet". Treating
                # it as that drops the anti-join and rescores the newest rows.
                raise
    return con.sql(
        f"""
        SELECT {columns} FROM (
            SELECT * FROM {posts_source(platform, since_days=since_days)}
            QUALIFY row_number() OVER (
                PARTITION BY platform, platform_post_id ORDER BY collected_at DESC
            ) = 1
        ) p
        WHERE text IS NOT NULL AND length(trim(text)) > 0
        {anti}
        ORDER BY {f"({priority_sql}) DESC, " if priority_sql else ""}collected_at DESC
        {f"LIMIT {int(limit)}" if limit else ""}
        """
    ).df()


def metrics_source(platform: str = "*") -> str:
    return _source(f"metrics/platform={platform}/dt=*/run=*.parquet")


def authors_source(platform: str = "*") -> str:
    return _source(f"authors/platform={platform}/dt=*/run=*.parquet")


def latest_authors(con: duckdb.DuckDBPyConnection, platform: str = "*"):
    """One row per author: their most recently collected profile snapshot.

    Sticky, like `latest_posts`, and intentionally so: a suspended or deleted
    account keeps its last known profile rather than vanishing from the corpus.
    That is the right semantics here - unlike `latest_engagements` /
    `latest_follows`, where the same stickiness is a trap."""
    return con.sql(
        f"""
        SELECT * FROM {authors_source(platform)}
        QUALIFY row_number() OVER (
            PARTITION BY platform, platform_user_id ORDER BY collected_at DESC
        ) = 1
        """
    )


def embeddings_source(platform: str = "*", model: str = "*") -> str:
    return _source(f"embeddings/platform={platform}/model={model}/dt=*/run=*.parquet")


def latest_embeddings(con: duckdb.DuckDBPyConnection, platform: str = "*", model: str = "*"):
    """One embedding row per post (latest), for a given model."""
    return con.sql(
        f"""
        SELECT * FROM {embeddings_source(platform, model)}
        QUALIFY row_number() OVER (
            PARTITION BY platform, platform_post_id, model ORDER BY embedded_at DESC
        ) = 1
        """
    )


def topics_source(platform: str = "*", model: str = "*") -> str:
    glob = f"r2://{BUCKET}/topics/platform={platform}/model={model}/dt=*/run=*.parquet"
    return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"


def relevance_source(platform: str = "*", model: str = "*") -> str:
    """Learned Kenya-relevance probabilities, one row per post per model.

    A second opinion on `kma.measure.domain_bucket`, not a replacement: the
    gate still decides `kenya_share`. Readers pick a threshold themselves,
    because the probability is persisted and the cut is not tuned.
    """
    glob = f"r2://{BUCKET}/relevance/platform={platform}/model={model}/dt=*/run=*.parquet"
    return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"


def latest_topics(con: duckdb.DuckDBPyConnection, platform: str = "*", model: str = "*"):
    """One topic assignment per post (latest run), for a given model."""
    return con.sql(
        f"""
        SELECT * FROM {topics_source(platform, model)}
        QUALIFY row_number() OVER (
            PARTITION BY platform_post_id ORDER BY assigned_at DESC
        ) = 1
        """
    )


def labels_source(platform: str = "*") -> str:
    return _source(f"labels/platform={platform}/dt=*/run=*.parquet")


def latest_labels(con: duckdb.DuckDBPyConnection, platform: str = "*"):
    """One sentiment/emotion label row per post (latest)."""
    return con.sql(
        f"""
        SELECT * FROM {labels_source(platform)}
        QUALIFY row_number() OVER (
            PARTITION BY platform, platform_post_id ORDER BY labeled_at DESC
        ) = 1
        """
    )


def incitement_source(platform: str = "*") -> str:
    return _source(f"incitement/platform={platform}/dt=*/run=*.parquet")


def latest_incitement(con: duckdb.DuckDBPyConnection, platform: str = "*"):
    """One incitement-score row per post (latest). Separate prefix from labels/
    on purpose: latest_labels dedups on platform_post_id alone, so a second
    writer under labels/ would shadow sentiment/emotion rows."""
    return con.sql(
        f"""
        SELECT * FROM {incitement_source(platform)}
        QUALIFY row_number() OVER (
            PARTITION BY platform, platform_post_id ORDER BY scored_at DESC
        ) = 1
        """
    )


def hatespeech_source(platform: str = "*") -> str:
    return _source(f"hatespeech/platform={platform}/dt=*/run=*.parquet")


def latest_hatespeech(con: duckdb.DuckDBPyConnection, platform: str = "*"):
    """One hate-speech-score row per post (latest). Separate prefix from labels/
    and incitement/ on purpose: latest_* dedups on platform_post_id alone, so a
    second writer under an existing prefix would shadow its rows."""
    return con.sql(
        f"""
        SELECT * FROM {hatespeech_source(platform)}
        QUALIFY row_number() OVER (
            PARTITION BY platform, platform_post_id ORDER BY scored_at DESC
        ) = 1
        """
    )


def engagements_source(platform: str = "*") -> str:
    return _source(f"engagements/platform={platform}/dt=*/run=*.parquet")


def latest_engagements(con: duckdb.DuckDBPyConnection, platform: str = "*"):
    """Every (post, user, kind) engagement edge EVER OBSERVED - not the current
    set. Incidence only; the platform does not expose when a retweet happened.

    There are no tombstones, so an edge seen once in a census pass is retained
    forever and an undone retweet is invisible. Absence of a row means never
    observed, not not-present. "Ever retweeted X" is answerable here;
    "is currently retweeting X" is not derivable from this data at all."""
    return con.sql(
        f"""
        SELECT * FROM {engagements_source(platform)}
        QUALIFY row_number() OVER (
            PARTITION BY platform, platform_post_id, platform_user_id, kind
            ORDER BY collected_at DESC
        ) = 1
        """
    )


def follows_source(platform: str = "*") -> str:
    return _source(f"follows/platform={platform}/dt=*/run=*.parquet")


def latest_follows(con: duckdb.DuckDBPyConnection, platform: str = "*"):
    """Every (follower, followed) edge EVER OBSERVED - not the current graph.

    Tombstone-free like `latest_engagements`: unfollows are invisible and the
    graph only ever grows. Anything reasoning about the follow graph as it
    stands today is reading this wrong."""
    return con.sql(
        f"""
        SELECT * FROM {follows_source(platform)}
        QUALIFY row_number() OVER (
            PARTITION BY platform, follower_id, followed_id ORDER BY collected_at DESC
        ) = 1
        """
    )


def coordination_source(
    kind: str = "edges",
    platform: str = "*",
    channel: str = "*",
    method: str = "*",
) -> str:
    """A read_parquet(...) expression for persisted coordination artifacts."""
    if kind == "edges":
        glob = (
            f"r2://{BUCKET}/coordination/platform={platform}/kind=edges"
            f"/channel={channel}/method={method}/dt=*/run=*.parquet"
        )
    elif kind == "clusters":
        glob = f"r2://{BUCKET}/coordination/platform={platform}/kind=clusters/dt=*/run=*.parquet"
    elif kind == "scorecards":
        # One row per CLUSTER (clusters are one row per MEMBER) - the triage
        # layer: inauthenticity_index, topic_entropy, near_dup_rate, hate_index.
        glob = (
            f"r2://{BUCKET}/coordination/platform={platform}"
            f"/kind=scorecards/dt=*/run=*.parquet"
        )
    elif kind == "triage_clusters":
        # The SAME shape as kind=clusters, from the same validated edges, at a
        # lower Leiden resolution. Deliberately a separate prefix so the
        # published cluster count and the collector's targeting cannot pick it
        # up: measured 2026-08-15, resolution 0.05 -> 0.005 takes the live corpus
        # from 154 clusters to 852, which as a headline would be a methodology
        # break rather than a finding. Recall against confirmed operations rises
        # 18.6% -> ~40% over the same move, with zero null yield, which is why
        # it is worth computing at all.
        glob = (
            f"r2://{BUCKET}/coordination/platform={platform}"
            f"/kind=triage_clusters/dt=*/run=*.parquet"
        )
    elif kind == "verdicts":
        # One row per adjudicated cluster: what a reader judged the coordination
        # to BE. Its own kind rather than columns on scorecards because it has a
        # different provenance (a model or a person, not a computation) and a
        # different cadence, and conflating the two would let a judgement look
        # like a measurement.
        glob = (
            f"r2://{BUCKET}/coordination/platform={platform}"
            f"/kind=verdicts/dt=*/run=*.parquet"
        )
    elif kind == "run_metrics":
        glob = (
            f"r2://{BUCKET}/coordination/platform={platform}"
            f"/kind=run_metrics/dt=*/run=*.parquet"
        )
    else:
        raise ValueError(f"unknown coordination kind {kind!r}")
    return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"


def coordination_run_latest(
    con: duckdb.DuckDBPyConnection,
    kind: str = "clusters",
    platform: str = "x",
    channel: str = "*",
    method: str = "*",
):
    """Rows of the most recent persisted coordination run, as a coherent set.

    `dense_rank` over `computed_at` rather than the per-entity `row_number` the
    `latest_coordination_*` helpers use, which is the same distinction
    `latest_stories` already draws. Anything published to a reader needs this
    one: a sticky union of several runs reports a cluster count that no single
    run ever produced.

    `kind="edges"` partitions by (channel, method) because `persist_edges` takes
    its own `now` per call and is invoked once per channel x method, so every
    partition carries a slightly different `computed_at`. Ranking them together
    would return whichever channel happened to be written last and silently drop
    the rest. The cost is that if a run dies midway, the newest run per partition
    can straddle two runs - visible as disagreeing `computed_at` values, which is
    better than a missing channel."""
    src = coordination_source(kind, platform, channel, method)
    partition = "PARTITION BY channel, method " if kind == "edges" else ""
    return con.sql(
        f"""
        SELECT * FROM {src}
        QUALIFY dense_rank() OVER ({partition}ORDER BY computed_at DESC) = 1
        """
    )


def latest_coordination_edges(
    con: duckdb.DuckDBPyConnection,
    platform: str = "x",
    channel: str = "*",
    method: str = "*",
):
    """STICKY UNION across runs - not the current edge set. Use
    `coordination_run_latest("edges", ...)` for anything a reader sees.

    `row_number()` per (src, dst, channel, method) keeps the newest row FOR EACH
    PAIR, so a pair that validated once and never again survives forever. The
    result is a monotonic high-water mark that only ever grows: measured
    2026-08-12 at 134,800 co_retweet edges against a true latest-run 97,240.

    Kept for deliberate cross-run archaeology ("was this pair ever validated"),
    which is the only question it answers correctly."""
    return con.sql(
        f"""
        SELECT * FROM {coordination_source('edges', platform, channel, method)}
        QUALIFY row_number() OVER (
            PARTITION BY src, dst, channel, method ORDER BY computed_at DESC
        ) = 1
        """
    )


def coordination_metrics(con: duckdb.DuckDBPyConnection, platform: str = "x"):
    """Every persisted coordination-pass counter, oldest first.

    Deliberately NOT a `latest_*` helper. The other coordination artifacts are
    state - you want the newest. This one is a series: the questions it exists
    to answer ("did corroborated clusters move when the census changed") are
    only answerable across runs, and reading just the newest row reproduces the
    exact mistake that made the census-tuning Q2 figure wrong.

    Adds `edges_per_tested`, which is the comparable form of
    `edges_bonferroni`. The raw count is taken under a moving threshold -
    `alpha / edges_tested`, where the family grows with the corpus every pass
    and differs ~300x between channels within a single run - so plotting it as
    a trend conflates "more coordination" with "larger tested family"."""
    return con.sql(
        f"""
        SELECT *,
               edges_bonferroni::DOUBLE / nullif(edges_tested, 0) AS edges_per_tested
        FROM {coordination_source('run_metrics', platform)}
        ORDER BY computed_at, channel
        """
    )


def census_runs_source(platform: str = "*") -> str:
    """A read_parquet(...) expression for collector-written census-pass counters.

    Written by `kenya_monitor.storage.write_census_run`. Joining this to
    `coordination_metrics` is how census supply (candidates, backlog) is read
    against detection outcome (pairable accounts, corroborated clusters)."""
    glob = f"r2://{BUCKET}/census_runs/platform={platform}/dt=*/run=*.parquet"
    return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"


def census_runs(con: duckdb.DuckDBPyConnection, platform: str = "x"):
    """Every census pass's counters, oldest first. A series, not a state - see
    `coordination_metrics`."""
    return con.sql(
        f"SELECT * FROM {census_runs_source(platform)} ORDER BY collected_at"
    )


def deletion_rates(
    con: duckdb.DuckDBPyConnection, platform: str = "x", min_checked: int = 3
):
    """Per-author deletion rate from the metrics re-check series.

    `metrics/` carries one row per re-check since 2026-09-15, with `status`
    recording whether the post was still there. Rows written before that have
    no status and are excluded rather than counted as present - a NULL means
    "this predates the column", not "the post existed".

    `absence_cause` separates a deleted post from a gone account. Both are
    concealment signals and they are not the same one, so they are returned
    apart rather than summed.

    THE BIAS THAT MUST TRAVEL WITH THIS. `collect_metrics` samples the top 5%
    of posts by engagement, so this is the deletion rate among HIGH-ENGAGEMENT
    posts, not among posts. Quoting it as a corpus rate is the same error that
    made the raw toxicity series unpublishable. The unbiased version is the
    same computation restricted to `posts/type=control`, which is sampled by
    time rather than by engagement.
    """
    return con.sql(
        f"""
        WITH checked AS (
            SELECT platform_post_id, status, absence_cause
            FROM {metrics_source(platform)}
            WHERE status IS NOT NULL
            QUALIFY row_number() OVER (
                PARTITION BY platform_post_id ORDER BY collected_at DESC) = 1
        ),
        joined AS (
            SELECT p.author_id, c.status, c.absence_cause
            FROM checked c
            JOIN (
                SELECT platform_post_id, any_value(author_id) AS author_id
                FROM {posts_source(platform)} GROUP BY 1
            ) p USING (platform_post_id)
        )
        SELECT author_id,
               count(*) AS checked,
               count(*) FILTER (status = 'absent') AS absent,
               count(*) FILTER (absence_cause = 'post_deleted') AS deleted,
               count(*) FILTER (absence_cause = 'author_gone') AS author_gone,
               count(*) FILTER (status = 'absent') / count(*)::DOUBLE AS absent_rate
        FROM joined
        GROUP BY author_id
        HAVING count(*) >= {int(min_checked)}
        ORDER BY absent_rate DESC, checked DESC
        """
    )


def coord2_scores_source(platform: str = "*") -> str:
    """A read_parquet(...) expression for persisted v2 account scores.

    A SEPARATE prefix from `coordination/` because v1's unit is a cluster and
    v2's is an account (see `coord2_run.persist`). Every run is one whole
    ranking, so a read that does not pin `run` unions several rankings and
    produces an account ordering that was never computed."""
    glob = f"r2://{BUCKET}/coord2/platform={platform}/kind=scores/dt=*/run=*.parquet"
    # `filename=true` rather than hive partitioning: `run=` is part of the OBJECT
    # name, not a directory, so hive partitioning never exposes it - and the run
    # id is the only thing that identifies one ranking.
    return (
        f"(SELECT * EXCLUDE (filename), "
        f"regexp_extract(filename, 'run=([^/]+)\\.parquet', 1) AS run "
        f"FROM read_parquet('{glob}', union_by_name=true, hive_partitioning=true, "
        f"filename=true))"
    )


def coord2_runs(con: duckdb.DuckDBPyConnection, platform: str = "x"):
    """One row per persisted v2 run: its id, snapshot and account count."""
    return con.sql(
        f"""
        SELECT run, any_value(snapshot) AS snapshot,
               max(computed_at) AS computed_at, count(*) AS accounts
        FROM {coord2_scores_source(platform)}
        GROUP BY run ORDER BY computed_at
        """
    )


def coord2_scores(con: duckdb.DuckDBPyConnection, run: str, platform: str = "x"):
    """One v2 ranking, ranked. `run` is required rather than defaulted to the
    latest: every caller here is comparing two rankings, and a silent "latest"
    is how a comparison ends up made against itself."""
    return con.sql(
        f"""
        SELECT *, row_number() OVER (ORDER BY centrality DESC) AS rank
        FROM {coord2_scores_source(platform)}
        WHERE run = '{run}'
        """
    )


def deep_timelines_source(platform: str = "*") -> str:
    """A read_parquet(...) expression for the deep-timeline ledger.

    Written by `kenya_monitor.storage.write_deep_timeline_run`: one row per
    account deepened, carrying the pre-treatment state (`rank_value`,
    `stratum`, `held_posts_before`, `held_entities_before`) that makes the
    artefact check a join on `user_id` rather than archaeology. Deepening an
    account because v2 surfaced it changes what v2 sees of it, so no v2 run
    taken after a depth pass should be read without this beside it."""
    glob = f"r2://{BUCKET}/deep_timelines/platform={platform}/dt=*/run=*.parquet"
    return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"


def deepened_accounts(con: duckdb.DuckDBPyConnection, platform: str = "x", before=None):
    """Accounts actually deepened, with their first pre-treatment state.

    First rather than last: the covariate the check conditions on is what was
    known before ANY depth was added, and a refresh pass records the account as
    it stood after the first one.

    Held-back accounts are excluded here and returned by `held_out_accounts`
    instead. They are in the same prefix because they are the same selection -
    but an account chosen and deliberately not fetched is the control arm, and
    counting it as treated would erase the comparison it exists to make."""
    clauses = ["status <> 'holdout'"]
    if before:
        clauses.append(f"collected_at <= TIMESTAMP '{before}'")
    where = "WHERE " + " AND ".join(clauses)
    return con.sql(
        f"""
        SELECT user_id,
               min(collected_at) AS first_deepened_at,
               arg_min(rank_value, collected_at) AS rank_value_before,
               arg_min(stratum, collected_at) AS stratum,
               arg_min(held_posts_before, collected_at) AS held_posts_before,
               arg_min(held_entities_before, collected_at) AS held_entities_before,
               sum(posts_written) AS posts_written,
               count(*) AS passes
        FROM {deep_timelines_source(platform)}
        {where}
        GROUP BY user_id
        """
    )


def held_out_accounts(con: duckdb.DuckDBPyConnection, platform: str = "x"):
    """The untreated control arm: accounts a depth pass selected and did not
    fetch (`deep_timelines.hold_out`).

    They matter more than they look. A pass that deepens its whole target set
    leaves "the top 500 churned" indistinguishable from "a recomputed ranking
    churns", and it does - untreated retention between the 2026-09-14 pair of
    runs was 51.5%."""
    return con.sql(
        f"""
        SELECT user_id,
               min(collected_at) AS held_out_at,
               arg_min(rank_value, collected_at) AS rank_value_before,
               arg_min(stratum, collected_at) AS stratum,
               arg_min(held_posts_before, collected_at) AS held_posts_before
        FROM {deep_timelines_source(platform)}
        WHERE status = 'holdout'
        GROUP BY user_id
        """
    )


def collection_runs_source(platform: str = "*") -> str:
    """A read_parquet(...) expression for the collector's per-query audit trail.

    Written by `kenya_monitor.storage.write_collection_run`. Carries the
    *rendered* query string, which is recorded nowhere else - so this is the only
    way to answer "what did we actually ask X for" after the fact."""
    glob = f"r2://{BUCKET}/collection_runs/platform={platform}/dt=*/run=*.parquet"
    return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"


def collection_runs(con: duckdb.DuckDBPyConnection, platform: str = "x"):
    """Every collection pass's record, oldest first. A series, not a state - see
    `coordination_metrics`. `run_id` is unique per pass, so there is nothing to
    dedupe."""
    return con.sql(
        f"SELECT * FROM {collection_runs_source(platform)} ORDER BY collected_at"
    )


def stories_source(platform: str = "*") -> str:
    """A read_parquet(...) expression for persisted story artifacts (Phase 4)."""
    glob = f"r2://{BUCKET}/stories/platform={platform}/dt=*/run=*.parquet"
    return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"


def latest_stories(con: duckdb.DuckDBPyConnection, platform: str = "x"):
    """Rows of the most recent persisted stories run for a platform."""
    return con.sql(
        f"""
        SELECT * FROM {stories_source(platform)}
        QUALIFY dense_rank() OVER (ORDER BY computed_at DESC) = 1
        """
    )
