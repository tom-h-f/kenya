from __future__ import annotations

import os
from collections.abc import Sequence
import re
from datetime import datetime, timedelta, timezone

import logging

import duckdb
import pyarrow as pa

from kenya_monitor.collectors.base import Author, Engagement, FollowEdge, MetricSnapshot, Post
from kenya_monitor.config import (
    COLLECTOR_MEMORY_LIMIT,
    COLLECTOR_TEMP_DIR,
    COLLECTOR_THREADS,
    R2Config,
)

log = logging.getLogger("kenya_monitor")

POST_SCHEMA = pa.schema(
    [
        ("platform", pa.string()),
        ("platform_post_id", pa.string()),
        ("author_id", pa.string()),
        ("author_handle", pa.string()),
        ("text", pa.string()),
        ("created_at", pa.timestamp("us", tz="UTC")),
        ("url", pa.string()),
        ("source_query", pa.string()),
        ("lang", pa.string()),
        ("in_reply_to_id", pa.string()),
        ("is_repost", pa.bool_()),
        ("repost_of_id", pa.string()),
        ("like_count", pa.int64()),
        ("reply_count", pa.int64()),
        ("repost_count", pa.int64()),
        ("quote_count", pa.int64()),
        ("view_count", pa.int64()),
        ("hashtags", pa.list_(pa.string())),
        ("cashtags", pa.list_(pa.string())),
        ("mentions", pa.list_(pa.string())),
        ("urls", pa.list_(pa.string())),
        ("quoted_post_id", pa.string()),
        ("is_quote", pa.bool_()),
        ("conversation_id", pa.string()),
        ("in_reply_to_user_id", pa.string()),
        ("source_label", pa.string()),
        ("place_name", pa.string()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("has_media", pa.bool_()),
        ("media_count", pa.int64()),
        ("media_urls", pa.list_(pa.string())),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)

METRIC_SCHEMA = pa.schema(
    [
        ("platform", pa.string()),
        ("platform_post_id", pa.string()),
        ("like_count", pa.int64()),
        ("reply_count", pa.int64()),
        ("repost_count", pa.int64()),
        ("quote_count", pa.int64()),
        ("view_count", pa.int64()),
        # A re-check that found nothing is data, not a gap. Before 2026-09-15
        # `refresh_metrics` skipped these, so a reader could not tell "never
        # checked" from "checked and gone" - and deletion is the concealment
        # signal this project can actually reach.
        ("status", pa.string()),
        ("absence_cause", pa.string()),
        # Rows from the engagement arm and the random arm must never be pooled
        # into one rate: the first is conditional on being popular.
        ("arm", pa.string()),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)

AUTHOR_SCHEMA = pa.schema(
    [
        ("platform", pa.string()),
        ("platform_user_id", pa.string()),
        ("handle", pa.string()),
        ("display_name", pa.string()),
        ("bio", pa.string()),
        ("location", pa.string()),
        ("followers_count", pa.int64()),
        ("following_count", pa.int64()),
        ("tweet_count", pa.int64()),
        ("listed_count", pa.int64()),
        ("verified", pa.bool_()),
        ("blue", pa.bool_()),
        ("created_at", pa.timestamp("us", tz="UTC")),
        ("profile_image_url", pa.string()),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)


ENGAGEMENT_SCHEMA = pa.schema(
    [
        ("platform", pa.string()),
        ("platform_post_id", pa.string()),
        ("platform_user_id", pa.string()),
        ("kind", pa.string()),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)

FOLLOW_SCHEMA = pa.schema(
    [
        ("platform", pa.string()),
        ("follower_id", pa.string()),
        ("followed_id", pa.string()),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)

# Audit trail for targeted collection: the only place the RENDERED query string
# is recorded. `posts.source_query` keeps the bare term, so without this there
# is no way to reconstruct what was actually asked of the platform, or when.
# For a project that searches for ethnic hate speech this is the difference
# between "we monitored hate speech" and "here is exactly what we searched for".
COLLECTION_RUN_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("target_type", pa.string()),
        ("term", pa.string()),
        ("source", pa.string()),
        ("fp_risk", pa.string()),
        ("query", pa.string()),
        ("since", pa.string()),
        ("until", pa.string()),
        ("n_posts", pa.int64()),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)


# One row per census pass. Object-level degree is already recoverable from the
# engagements/ prefix by grouping on platform_post_id; what is NOT recoverable
# after the fact is the denominator - how many in-band candidates existed, how
# many were selected, and how many were skipped because their TTL had not
# lapsed. Without those, "coverage has saturated" is unfalsifiable, and that is
# open question Q3 in docs/analysis/census-tuning.md.
#
# Separate prefix from collection_runs/ for the same reason incitement/ is
# separate from labels/: different grain and schema under one glob makes
# union_by_name reads ambiguous.
CENSUS_TTL_SCHEMA = pa.schema(
    [
        ("object_id", pa.string()),
        ("censused_at", pa.string()),
        ("captured_at", pa.string()),
    ]
)

# One row per SAMPLED WINDOW of the control arm, whether or not it held any
# frame post. A window with nothing in it is an observation; dropping it would
# bias every rate computed from the arm upward, which is the one failure this
# arm exists to avoid.
# One row per tag CONSIDERED by trend discovery, censused or not. The series of
# what emerged cannot be reconstructed later - the 7-day search window closes
# over it - so a tag we decided to skip is recorded beside one we chased.
TREND_CANDIDATE_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("platform", pa.string()),
        ("tag", pa.string()),
        ("recent_windows", pa.int64()),
        ("prior_windows", pa.int64()),
        ("recent_rate", pa.float64()),
        ("prior_rate", pa.float64()),
        ("emergence", pa.float64()),
        ("posts", pa.int64()),
        ("authors", pa.int64()),
        # Recorded, never selected on - see trend_discovery's module docstring.
        ("posts_per_author", pa.float64()),
        ("first_seen", pa.timestamp("us", tz="UTC")),
        ("last_seen", pa.timestamp("us", tz="UTC")),
        ("censused", pa.bool_()),
        ("collected_posts", pa.int64()),
        ("code_version", pa.string()),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)

CONTROL_RUN_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("platform", pa.string()),
        ("window_start", pa.timestamp("us", tz="UTC")),
        ("window_end", pa.timestamp("us", tz="UTC")),
        ("window_minutes", pa.int64()),
        # The frame as it stood for this window, recorded rather than referenced.
        # The frame file is pre-registered but not immutable, and a rate is only
        # comparable to another computed on the same frame.
        ("frame_keyword", pa.string()),
        ("frame_anchors", pa.string()),
        ("frame_terms", pa.int64()),
        ("cap", pa.int64()),
        # Recorded rather than assumed. Retweets are amplification rather than
        # authored text, so including or excluding them changes what the
        # denominator IS - and a rate computed over one is not comparable with
        # a rate computed over the other.
        ("include_retweets", pa.bool_()),
        ("posts", pa.int64()),
        # False is the census claim; True says this window may have held more
        # than we took, so it is a ranked sample of an unknown larger set.
        ("truncated", pa.bool_()),
        ("seed", pa.int64()),
        ("population", pa.int64()),
        ("code_version", pa.string()),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)

CENSUS_RUN_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("platform", pa.string()),
        ("pass_kind", pa.string()),  # baseline | toxic | merged
        ("code_version", pa.string()),
        # parameters in force for this pass
        ("lookback_days", pa.int64()),
        ("band_min", pa.int64()),
        ("band_max", pa.int64()),
        ("refresh_hours", pa.int64()),
        ("retweeters_limit", pa.int64()),
        ("top_retweeted", pa.int64()),
        # supply: the whole in-band population, and the part not yet worked
        ("candidates_in_band", pa.int64()),
        ("candidates_uncensused", pa.int64()),
        # selection -> work actually done
        ("selected_retweeted", pa.int64()),
        ("selected_deg_min", pa.int64()),
        ("selected_deg_max", pa.int64()),
        ("due_retweeted", pa.int64()),
        ("fetched_retweeted", pa.int64()),
        ("skipped_ttl_retweeted", pa.int64()),
        # what came back. NOTE: degree_* and n_over_band_max measure the FETCH,
        # which SNOWBALL_RETWEETERS_LIMIT truncates - a 5,000-retweet object
        # registers as 300. Sound as a regression guard, not as a distribution.
        ("engagement_rows", pa.int64()),
        ("degree_p50", pa.int64()),
        ("degree_p90", pa.int64()),
        ("degree_max", pa.int64()),
        ("n_over_band_max", pa.int64()),
        # the other arms of the same pass. The conversation arm carries the same
        # supply/selection/work triple as the retweeted one: without it, banding
        # it would be another change whose effect nothing recorded.
        ("top_conversations", pa.int64()),
        ("conversations_in_band", pa.int64()),
        ("conversations_unthreaded", pa.int64()),
        ("conv_deg_min", pa.int64()),
        ("conv_deg_max", pa.int64()),
        ("selected_conversations", pa.int64()),
        ("selected_missing", pa.int64()),
        ("due_conversations", pa.int64()),
        ("reply_rows", pa.int64()),
        ("hydrated_rows", pa.int64()),
        ("authors_written", pa.int64()),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)


# One row per ACCOUNT deepened, not per pass. The grain is deliberate: this
# exists so a later v2 run can answer one question by a join rather than by
# archaeology - did the accounts we deep-timelined rise in rank because they are
# coordinated, or because we gave them more posts to match on?
#
# `type=deep_timeline` quarantines the rows from every prevalence denominator,
# but it does nothing about that ranking artefact, because coordination reads
# every type (which is the point of collecting them). The check needs the
# treated set and its pre-treatment state, keyed on `user_id` so it joins
# straight onto `coord2/kind=scores`.
#
# Its own prefix, as docs/plans/2026-09-08-collector-depth.md's Task 1 handoff
# recommended after rejecting both census_runs/ (wrong schema) and
# collection_runs/ (the rendered-query audit trail): different grain and schema
# under one glob makes union_by_name reads ambiguous.
DEEP_TIMELINE_RUN_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("platform", pa.string()),
        ("user_id", pa.string()),
        # Why this account was chosen, as it was known BEFORE the fetch. Without
        # the pre-treatment counts the artefact check has no covariate to
        # condition on and can only compare treated against untreated accounts
        # that were never comparable.
        ("source", pa.string()),  # coord2_scores | suspicion
        ("source_run", pa.string()),  # the scores object the target came from
        ("rank_metric", pa.string()),  # centrality | suspicion
        ("rank_value", pa.float64()),
        ("stratum", pa.int64()),
        ("held_posts_before", pa.int64()),
        ("held_entities_before", pa.int64()),
        # What the fetch bought.
        ("depth", pa.int64()),
        ("posts_written", pa.int64()),
        ("status", pa.string()),
        ("code_version", pa.string()),
        ("collected_at", pa.timestamp("us", tz="UTC")),
    ]
)


def run_id(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ")


def _dt_partition(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d")


_DT_IN_KEY = re.compile(r"/dt=(\d{4}-\d{2}-\d{2})/")
_MERGED_FILE = re.compile(r"^(?P<part>.+/dt=\d{4}-\d{2}-\d{2})/files=(?P<n>\d+)\.parquet$")

# Written by `kma.compact` on cloud: one merged file per closed day partition,
# beside the corpus. Originals stay in place; see `Storage._view`.
COMPACT_PREFIX = "compact"
COMPACTED_KINDS = ("posts/", "engagements/", "authors/", "follows/", "metrics/", "hatespeech/")


def _file_dt(path: str) -> str:
    m = _DT_IN_KEY.search(path)
    return m.group(1) if m else ""


class Storage:
    """Writes immutable Parquet run-files to R2 and reads them back via DuckDB."""

    def __init__(self, cfg: R2Config, con: duckdb.DuckDBPyConnection | None = None):
        self.cfg = cfg
        self.con = con or duckdb.connect()
        self._init_r2()

    def _init_r2(self) -> None:
        self.con.execute("INSTALL httpfs; LOAD httpfs;")
        self._tune()
        self.con.execute(
            """
            CREATE OR REPLACE SECRET r2 (
                TYPE r2,
                KEY_ID ?,
                SECRET ?,
                ACCOUNT_ID ?
            );
            """,
            [self.cfg.access_key_id, self.cfg.secret_access_key, self.cfg.account_id],
        )

    def _tune(self) -> None:
        """Bound DuckDB so a big scan spills instead of getting OOM-killed.

        DuckDB sizes its budget from the HOST, not the container cgroup, so on
        pi0 it plans against ~4GB while `mem_limit: 1g` kills it well before
        that. The census candidate query already reached 467MB of the 1GB
        limit; without a bound, a growing corpus takes the collector down
        rather than running slower.

        Best effort: setting names drift between DuckDB versions, and a tuning
        failure must not stop collection."""
        try:
            COLLECTOR_TEMP_DIR.mkdir(parents=True, exist_ok=True)
        except OSError:
            log.warning("storage: could not create temp dir %s", COLLECTOR_TEMP_DIR)
        for stmt in (
            f"SET memory_limit='{COLLECTOR_MEMORY_LIMIT}'",
            f"SET threads={int(COLLECTOR_THREADS)}",
            f"SET temp_directory='{COLLECTOR_TEMP_DIR}'",
            "SET preserve_insertion_order=false",
        ):
            try:
                self.con.execute(stmt)
            except Exception:
                log.warning("storage: could not apply %r", stmt)

    def _uri(self, key: str) -> str:
        return f"r2://{self.cfg.bucket}/{key}"

    def _list(self, glob: str) -> list[str]:
        return sorted(r[0] for r in self.con.sql(f"SELECT file FROM glob('{glob}')").fetchall())

    def _view(self, prefix: str, since_days: int | None = None, *, filename: bool = False) -> str:
        """A read_parquet expression over `prefix/dt=*/run=*.parquet`.

        `union_by_name` makes DuckDB open the footer of every matched file before
        a query runs, whatever its WHERE clause says about `dt`. Over the whole
        corpus that is ~12k R2 round trips: measured 503s and 1.17 GB RSS for
        posts alone, which OOM-killed the collector in its 1 GiB container on
        every cycle from at least 2026-11-17 to 2026-12-01.

        Two things cut the file count, and both list R2 first:

        - `since_days` keeps only partitions from the last `since_days` days,
          plus one day of slack for DuckDB's session timezone. It only narrows
          which files are opened: queries keep their own window predicates, so
          it must be at least as wide as the widest of them. If the window
          holds no file, the newest file stands in, so the view still binds and
          the query's own predicates return nothing.
        - For the kinds `kma.compact` merges, a closed day is read from its
          merged file instead of its run files, but only while the merged file
          was built from as many run files as the day holds now. A day that
          changed since is read raw, so a stale merge is never mixed in.
        """
        glob = self._uri(f"{prefix}/dt=*/run=*.parquet")
        opts = "union_by_name=true, hive_partitioning=true" + (", filename=true" if filename else "")
        compacted = prefix.startswith(COMPACTED_KINDS) and not filename
        if since_days is None and not compacted:
            return f"read_parquet('{glob}', {opts})"
        files = self._list(glob)
        if since_days is not None:
            cutoff = (datetime.now(timezone.utc).date() - timedelta(days=since_days + 1)).isoformat()
            files = [f for f in files if _file_dt(f) >= cutoff] or files[-1:]
        if compacted:
            listed, files = files, self._prefer_merged(prefix, files)
            if since_days is None and files == listed:
                return f"read_parquet('{glob}', {opts})"
        if not files:
            return f"read_parquet('{glob}', {opts})"
        paths = ", ".join(f"'{f}'" for f in files)
        return f"read_parquet([{paths}], {opts})"

    def _prefer_merged(self, prefix: str, files: list[str]) -> list[str]:
        merged: dict[str, tuple[int, str]] = {}
        for f in self._list(self._uri(f"{COMPACT_PREFIX}/{prefix}/dt=*/files=*.parquet")):
            m = _MERGED_FILE.search(f)
            if m:
                merged[m["part"]] = (int(m["n"]), f)
        by_part: dict[str, list[str]] = {}
        for f in files:
            by_part.setdefault(f.rsplit("/run=", 1)[0], []).append(f)
        root, compact_root = self._uri(""), self._uri(f"{COMPACT_PREFIX}/")
        out: list[str] = []
        for part, run_files in by_part.items():
            n, merged_file = merged.get(part.replace(root, compact_root, 1), (None, None))
            out.extend([merged_file] if n == len(run_files) else run_files)
        return out

    def _copy_table(self, table: pa.Table, key: str) -> None:
        self.con.register("_write_buf", table)
        try:
            self.con.execute(
                f"COPY _write_buf TO '{self._uri(key)}' (FORMAT parquet, COMPRESSION zstd);"
            )
        finally:
            self.con.unregister("_write_buf")

    def write_posts(self, posts: Sequence[Post], target_type: str, now: datetime | None = None) -> str | None:
        if not posts:
            return None
        platform = posts[0].platform
        table = pa.Table.from_pylist([p.as_row() for p in posts], schema=POST_SCHEMA)
        key = (
            f"posts/platform={platform}/type={target_type}"
            f"/dt={_dt_partition(now)}/run={run_id(now)}.parquet"
        )
        self._copy_table(table, key)
        return key

    def write_metrics(self, metrics: Sequence[MetricSnapshot], now: datetime | None = None) -> str | None:
        if not metrics:
            return None
        platform = metrics[0].platform
        table = pa.Table.from_pylist([m.as_row() for m in metrics], schema=METRIC_SCHEMA)
        key = f"metrics/platform={platform}/dt={_dt_partition(now)}/run={run_id(now)}.parquet"
        self._copy_table(table, key)
        return key

    def write_authors(self, authors: Sequence[Author], now: datetime | None = None) -> str | None:
        if not authors:
            return None
        platform = authors[0].platform
        table = pa.Table.from_pylist([a.as_row() for a in authors], schema=AUTHOR_SCHEMA)
        key = f"authors/platform={platform}/dt={_dt_partition(now)}/run={run_id(now)}.parquet"
        self._copy_table(table, key)
        return key

    def write_engagements(
        self, engagements: Sequence[Engagement], now: datetime | None = None
    ) -> str | None:
        if not engagements:
            return None
        platform = engagements[0].platform
        table = pa.Table.from_pylist([e.as_row() for e in engagements], schema=ENGAGEMENT_SCHEMA)
        key = f"engagements/platform={platform}/dt={_dt_partition(now)}/run={run_id(now)}.parquet"
        self._copy_table(table, key)
        return key

    def write_follows(self, edges: Sequence[FollowEdge], now: datetime | None = None) -> str | None:
        if not edges:
            return None
        platform = edges[0].platform
        table = pa.Table.from_pylist([e.as_row() for e in edges], schema=FOLLOW_SCHEMA)
        key = f"follows/platform={platform}/dt={_dt_partition(now)}/run={run_id(now)}.parquet"
        self._copy_table(table, key)
        return key

    def write_collection_run(
        self, rows: Sequence[dict], platform: str = "x", now: datetime | None = None
    ) -> str | None:
        """Append the query manifest for one targeted-collection pass."""
        if not rows:
            return None
        now = now or datetime.now(timezone.utc)
        rid = run_id(now)
        buf = [
            {
                "run_id": rid,
                "target_type": r.get("target_type"),
                "term": r.get("term"),
                "source": r.get("source"),
                "fp_risk": r.get("fp_risk"),
                "query": r.get("query"),
                "since": r.get("since"),
                "until": r.get("until"),
                "n_posts": int(r.get("n_posts", 0)),
                "collected_at": now,
            }
            for r in rows
        ]
        table = pa.Table.from_pylist(buf, schema=COLLECTION_RUN_SCHEMA)
        key = f"collection_runs/platform={platform}/dt={_dt_partition(now)}/run={rid}.parquet"
        self._copy_table(table, key)
        return key

    def write_census_ttl(
        self, state: dict[str, str], platform: str = "x", now: datetime | None = None
    ) -> str | None:
        """The snowball TTL ledger -> census_ttl/ prefix, one row per object.

        Two reasons, and the second is the load-bearing one.

        It is the ONLY per-object record of what the census selected. An object
        selected but returning no retweeters writes no `engagements/` row, so
        from the corpus alone "not selected" and "selected and empty" are
        indistinguishable - the ambiguity that held Track B's per-id
        reproduction to 0.404 recall. This ledger resolves it.

        And it is a working set, not a history. Measured 2026-09-08: 3,589
        objects spanning under 24 hours, because entries age out past
        SNOWBALL_REFRESH_HOURS. It exists only inside a Docker volume on pi0,
        so anything not captured while it is live is gone - the ledger cannot
        be reconstructed later from anything.
        """
        if not state:
            return None
        now = now or datetime.now(timezone.utc)
        rows = [
            {"object_id": str(oid), "censused_at": stamp, "captured_at": now.isoformat()}
            for oid, stamp in state.items()
        ]
        table = pa.Table.from_pylist(rows, schema=CENSUS_TTL_SCHEMA)
        key = f"census_ttl/platform={platform}/dt={_dt_partition(now)}/run={run_id(now)}.parquet"
        self._copy_table(table, key)
        return key

    def write_census_run(
        self, stats: dict, platform: str = "x", now: datetime | None = None
    ) -> str | None:
        """One census pass's counters -> census_runs/ prefix.

        Unlike the other writers this does NOT return early on an empty pass. A
        pass that selected nothing, or fetched nothing because every candidate
        was inside its TTL, is a real observation - it is the saturation signal
        Q3 is watching for, and skipping it would make saturation look like an
        outage."""
        if not stats:
            return None
        now = now or datetime.now(timezone.utc)
        rid = run_id(now)
        row = {f.name: None for f in CENSUS_RUN_SCHEMA}
        # Merging by name silently drops anything the schema does not declare,
        # and an undeclared column reads back as NULL - indistinguishable from a
        # genuine zero. Both `hot_objects` and `collect_snowball` write into this
        # one dict, so a rename on either side degrades a counter to NULL rather
        # than failing. Say so rather than losing it quietly.
        unknown = sorted(set(stats) - set(row))
        if unknown:
            log.warning(
                "census_runs: %d counter(s) not in CENSUS_RUN_SCHEMA, dropped: %s",
                len(unknown),
                ", ".join(unknown),
            )
        row.update({k: v for k, v in stats.items() if k in row})
        row.update(
            {
                "run_id": rid,
                "platform": platform,
                "code_version": os.getenv("GIT_SHA", ""),
                "collected_at": now,
            }
        )
        table = pa.Table.from_pylist([row], schema=CENSUS_RUN_SCHEMA)
        key = f"census_runs/platform={platform}/dt={_dt_partition(now)}/run={rid}.parquet"
        self._copy_table(table, key)
        return key

    def census_runs_view(self, platform: str = "*") -> str:
        """Per-pass census counters (supply, selection, degree distribution)."""
        return self._view(f"census_runs/platform={platform}")

    def write_trend_candidates(
        self, rows: Sequence[dict], platform: str = "x", now: datetime | None = None
    ) -> str | None:
        """Every tag trend discovery considered -> trend_candidates/ prefix.

        Written whether or not the tag was censused, for the same reason the
        control arm records empty windows: the rows we skipped are what make the
        selection rule auditable after the fact."""
        if not rows:
            return None
        now = now or datetime.now(timezone.utc)
        rid = run_id(now)
        blank = {f.name: None for f in TREND_CANDIDATE_SCHEMA}
        unknown = sorted({k for r in rows for k in r} - set(blank))
        if unknown:
            log.warning(
                "trend_candidates: %d field(s) not in schema, dropped: %s",
                len(unknown), ", ".join(unknown),
            )
        table = pa.Table.from_pylist(
            [
                {
                    **blank,
                    **{k: v for k, v in r.items() if k in blank},
                    "run_id": rid,
                    "platform": platform,
                    "code_version": os.getenv("GIT_SHA", ""),
                    "collected_at": now,
                }
                for r in rows
            ],
            schema=TREND_CANDIDATE_SCHEMA,
        )
        key = f"trend_candidates/platform={platform}/dt={_dt_partition(now)}/run={rid}.parquet"
        self._copy_table(table, key)
        return key

    def control_posts_view(self, platform: str = "*", since_days: int | None = None) -> str:
        """Control-arm posts joined to the window they were sampled from.

        Trend discovery normalises by SAMPLED WINDOW, so it needs the window a
        post came from, which lives in `control_runs/` rather than on the post.

        `since_days` is safe on both sides for a read bounded by `created_at`: a
        post is collected after it is created, and a window's record is written
        after the window closes (`control.py` never samples an unfinished one).
        """
        posts = self._view(f"posts/platform={platform}/type=control", since_days)
        runs = self._view(f"control_runs/platform={platform}", since_days)
        return f"""
            SELECT r.window_start, p.text, p.hashtags, p.author_id, p.created_at
            FROM {posts} p
            JOIN {runs} r
              ON p.created_at >= r.window_start AND p.created_at < r.window_end
        """

    def write_control_run(
        self, rows: Sequence[dict], platform: str = "x", now: datetime | None = None
    ) -> str | None:
        """One row per sampled control window -> control_runs/ prefix.

        Written even when a window returned nothing, unlike the post writers:
        the denominator of the control arm is sampled WINDOWS, so a window with
        no frame posts is data and a missing row is a hole in the sample."""
        if not rows:
            return None
        now = now or datetime.now(timezone.utc)
        rid = run_id(now)
        blank = {f.name: None for f in CONTROL_RUN_SCHEMA}
        unknown = sorted({k for r in rows for k in r} - set(blank))
        if unknown:
            log.warning(
                "control_runs: %d field(s) not in CONTROL_RUN_SCHEMA, dropped: %s",
                len(unknown),
                ", ".join(unknown),
            )
        table = pa.Table.from_pylist(
            [
                {
                    **blank,
                    **{k: v for k, v in r.items() if k in blank},
                    "run_id": rid,
                    "platform": platform,
                    "code_version": os.getenv("GIT_SHA", ""),
                    "collected_at": now,
                }
                for r in rows
            ],
            schema=CONTROL_RUN_SCHEMA,
        )
        key = f"control_runs/platform={platform}/dt={_dt_partition(now)}/run={rid}.parquet"
        self._copy_table(table, key)
        return key

    def control_runs_view(self, platform: str = "*") -> str:
        """The sampled windows: the control arm's denominator."""
        return self._view(f"control_runs/platform={platform}")

    def write_deep_timeline_run(
        self, rows: Sequence[dict], platform: str = "x", now: datetime | None = None
    ) -> str | None:
        """One row per account deepened -> deep_timelines/ prefix.

        The treated set for the feedback-artefact check (see
        DEEP_TIMELINE_RUN_SCHEMA). Written alongside the posts, in the same
        flush, so an aborted pass leaves a record of exactly the accounts whose
        posts landed rather than a record of what it intended to fetch."""
        if not rows:
            return None
        now = now or datetime.now(timezone.utc)
        rid = run_id(now)
        blank = {f.name: None for f in DEEP_TIMELINE_RUN_SCHEMA}
        unknown = sorted({k for r in rows for k in r} - set(blank))
        if unknown:
            log.warning(
                "deep_timelines: %d field(s) not in DEEP_TIMELINE_RUN_SCHEMA, dropped: %s",
                len(unknown),
                ", ".join(unknown),
            )
        table = pa.Table.from_pylist(
            [
                {
                    **blank,
                    **{k: v for k, v in r.items() if k in blank},
                    "run_id": rid,
                    "platform": platform,
                    "code_version": os.getenv("GIT_SHA", ""),
                    "collected_at": now,
                }
                for r in rows
            ],
            schema=DEEP_TIMELINE_RUN_SCHEMA,
        )
        key = f"deep_timelines/platform={platform}/dt={_dt_partition(now)}/run={rid}.parquet"
        self._copy_table(table, key)
        return key

    def deep_timeline_runs_view(self, platform: str = "*") -> str:
        """Which accounts were deepened, when, and what they held beforehand."""
        return self._view(f"deep_timelines/platform={platform}")

    def coord2_scores_view(self, platform: str = "x") -> str:
        """Persisted v2 detector scores (written by the analysis side).

        Read-only here, and read as DATA: the collector takes no dependency on
        `kma`. `filename=true` carries the source object's key through, because
        each run is a complete ranking of its own and provenance has to say
        which one a target came from."""
        return self._view(f"coord2/platform={platform}/kind=scores", filename=True)

    def collection_runs_view(self, platform: str = "*") -> str:
        """Rendered-query audit trail for targeted collection passes."""
        return self._view(f"collection_runs/platform={platform}")

    def hatespeech_view(self, platform: str = "*", since_days: int | None = None) -> str:
        """Analysis-written hate scores (kma.hatespeech). Read-only here: the
        collector runs no models, it selects targets from scored parquet.

        `dt` is the scoring date (`kma.hatespeech._write_run`), and a post is
        scored after it is created, so every score of a post created inside a
        window sits in a partition inside that window. That is what makes
        `since_days` safe for reads that join scores to windowed posts."""
        return self._view(f"hatespeech/platform={platform}", since_days)

    def relevance_view(self, platform: str = "*", model: str = "*") -> str:
        """Analysis-written Kenya-relevance probabilities (kma.relevance).

        The keyword `domain` column on `hatespeech/` has measured recall 0.655;
        this is the learned second opinion the promotion gate prefers where a
        post has one. Read-only here, like every other analysis output."""
        glob = self._uri(f"relevance/platform={platform}/model={model}/dt=*/run=*.parquet")
        return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"

    def healthcheck(self) -> int:
        """Round-trip a probe under a fixed key outside posts/ (overwritten each call)."""
        table = pa.table({"ok": [1], "at": [datetime.now(timezone.utc)]})
        key = "_healthcheck/probe.parquet"
        self._copy_table(table, key)
        return self.con.sql(f"SELECT count(*) FROM read_parquet('{self._uri(key)}')").fetchone()[0]

    def query(self, sql: str) -> duckdb.DuckDBPyRelation:
        return self.con.sql(sql)

    def posts_view(
        self, platform: str = "*", target_type: str = "*", since_days: int | None = None
    ) -> str:
        """A read_parquet expression for use in SQL (latest-state dedup left to caller).

        `dt` is the collection date and a post is collected after it is
        created, so a window on `created_at` or `collected_at` of N days never
        needs a partition older than N days."""
        return self._view(f"posts/platform={platform}/type={target_type}", since_days)

    def authors_view(self, platform: str = "*") -> str:
        return self._view(f"authors/platform={platform}")

    def engagements_view(self, platform: str = "*", since_days: int | None = None) -> str:
        return self._view(f"engagements/platform={platform}", since_days)

    def metrics_view(self, platform: str = "*") -> str:
        return self._view(f"metrics/platform={platform}")

    def follows_view(self, platform: str = "*") -> str:
        return self._view(f"follows/platform={platform}")

    def coordination_edges_view(
        self, platform: str = "*", channel: str = "*", method: str = "svn_fdr"
    ) -> str:
        """Persisted, statistically validated coordination edges (analysis-side).

        These are hub-capped, repetition-filtered and FDR-corrected by
        `kma.coordination`; preferring them over a local projection is what
        keeps the collector from re-deriving a weaker version of the same
        signal. Defaults to the `svn_fdr` method - the one the analysis side
        treats as its working edge set."""
        glob = self._uri(
            f"coordination/platform={platform}/kind=edges"
            f"/channel={channel}/method={method}/dt=*/run=*.parquet"
        )
        return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"

    def clusters_view(self, platform: str = "*") -> str:
        """Persisted coordination clusters (written by the analysis side)."""
        glob = self._uri(f"coordination/platform={platform}/kind=clusters/dt=*/run=*.parquet")
        return f"read_parquet('{glob}', union_by_name=true, hive_partitioning=true)"

    def stories_view(self, platform: str = "*") -> str:
        """Persisted flagged stories (written by the analysis side, Phase 4)."""
        return self._view(f"stories/platform={platform}")
