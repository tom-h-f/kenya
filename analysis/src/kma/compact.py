"""Merged copies of closed day partitions, for readers that span the history.

    uv run python -m kma.compact            # list what would be written
    uv run python -m kma.compact --apply    # write it

Every collector pass writes its own small run file, so on 2026-12-02 posts held
11,789 files over 871 day partitions. A `union_by_name` read opens every file's
footer before the query runs, whatever its WHERE clause, so read cost follows
the file count rather than the data: binding all posts took 503s and 1.17 GB
RSS from cloud, and OOM-killed the collector in its pi0 container.

This writes one file per closed partition under `compact/`, beside the corpus,
and leaves every original in place. Snapshots and windows pin original object
keys (`kma.bench`), so originals are never moved or deleted.

A merged file is named `files=<n>.parquet`, `n` being how many run files it
was built from. A reader uses it only while the partition still holds exactly
`n` run files (`kenya_monitor.storage.Storage`), so a partition that changed
after it was merged is read raw until the next merge, never half-merged.

Only kinds read by row content are merged. `coord2` names a ranking by its
file (`db.coord2_scores_source`) and the ledgers are a few files each.
Partitions dated today or yesterday are left alone: `dt` is the UTC write date
for every kind here, so only those can still gain files.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import duckdb

from kma.bench import _r2_client
from kma.db import BUCKET, COMPACT_PREFIX, MERGED_KINDS, connect

log = logging.getLogger(__name__)

KINDS = tuple(f"{kind}platform=x/" for kind in MERGED_KINDS)
MIN_AGE_DAYS = 2

_RUN_KEY = re.compile(r"^(?P<part>.+/dt=(?P<dt>\d{4}-\d{2}-\d{2}))/run=[^/]+\.parquet$")
_MERGED_KEY = re.compile(
    rf"^{COMPACT_PREFIX}/(?P<part>.+/dt=\d{{4}}-\d{{2}}-\d{{2}})/files=(?P<n>\d+)\.parquet$"
)


def _list(client, prefix: str) -> list[str]:
    keys: list[str] = []
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        keys.extend(o["Key"] for o in page.get("Contents", []))
    return keys


def partitions(keys: list[str]) -> dict[str, list[str]]:
    """Run-file keys grouped by their day partition."""
    parts: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        m = _RUN_KEY.match(key)
        if m:
            parts[m["part"]].append(key)
    return {p: sorted(ks) for p, ks in parts.items()}


def merged(keys: list[str]) -> dict[str, list[tuple[int, str]]]:
    """Merged-file keys grouped by the partition they stand for."""
    out: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for key in keys:
        m = _MERGED_KEY.match(key)
        if m:
            out[m["part"]].append((int(m["n"]), key))
    return out


def plan(
    raw: dict[str, list[str]], done: dict[str, list[tuple[int, str]]], today: date,
    min_age_days: int = MIN_AGE_DAYS,
) -> tuple[list[str], list[str]]:
    """(partitions to merge, stale merged keys to delete).

    A partition is merged when it is closed, holds more than one run file, and
    has no merged file built from its current file count."""
    cutoff = (today - timedelta(days=min_age_days)).isoformat()
    todo, stale = [], []
    for part, files in sorted(raw.items()):
        current = [k for n, k in done.get(part, []) if n == len(files)]
        stale.extend(k for n, k in done.get(part, []) if n != len(files))
        if part.rsplit("/dt=", 1)[1] <= cutoff and len(files) > 1 and not current:
            todo.append(part)
    for part, entries in done.items():
        if part not in raw:
            stale.extend(k for _, k in entries)
    return todo, stale


def merge_partition(con: duckdb.DuckDBPyConnection, part: str, files: list[str], uri) -> str:
    """Write one merged file for `part` and check it holds every source row."""
    srcs = ", ".join(f"'{uri(k)}'" for k in files)
    # hive_partitioning off: the partition columns live in the path, and the
    # merged file sits under the same path shape, so readers derive them again.
    source = f"read_parquet([{srcs}], union_by_name=true, hive_partitioning=false)"
    expected = con.sql(f"SELECT count(*) FROM {source}").fetchone()[0]
    key = f"{COMPACT_PREFIX}/{part}/files={len(files)}.parquet"
    con.execute(f"COPY (SELECT * FROM {source}) TO '{uri(key)}' (FORMAT parquet, COMPRESSION zstd)")
    got = con.sql(f"SELECT count(*) FROM read_parquet('{uri(key)}')").fetchone()[0]
    if got != expected:
        raise RuntimeError(f"{key}: wrote {got} rows, sources hold {expected}")
    return key


def run(apply: bool, kinds=KINDS, limit: int | None = None, today: date | None = None) -> dict:
    today = today or datetime.now(timezone.utc).date()
    client = _r2_client()
    con = connect()
    # Row order inside a merged file means nothing; without this DuckDB keeps it
    # and buffers a whole partition to do so.
    con.execute("SET preserve_insertion_order=false")
    counts = {"partitions": 0, "merged": 0, "stale_deleted": 0, "source_files": 0}
    for kind in kinds:
        raw = partitions(_list(client, kind))
        done = merged(_list(client, f"{COMPACT_PREFIX}/{kind}"))
        todo, stale = plan(raw, done, today)
        if limit is not None:
            todo = todo[: max(0, limit - counts["merged"])]
        n_files = sum(len(raw[p]) for p in todo)
        log.info("%s: %d partitions, %d to merge (%d files), %d stale merged",
                 kind, len(raw), len(todo), n_files, len(stale))
        counts["partitions"] += len(raw)
        if not apply:
            continue
        for part in todo:
            t = time.monotonic()
            key = merge_partition(con, part, raw[part], lambda k: f"r2://{BUCKET}/{k}")
            counts["merged"] += 1
            counts["source_files"] += len(raw[part])
            log.info("merged %d files -> %s (%.1fs)", len(raw[part]), key, time.monotonic() - t)
        for key in stale:
            client.delete_object(Bucket=BUCKET, Key=key)
            counts["stale_deleted"] += 1
        if limit is not None and counts["merged"] >= limit:
            break
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--apply", action="store_true", help="write; without it only report")
    parser.add_argument("--kind", action="append", help="limit to a prefix, e.g. posts/platform=x/")
    parser.add_argument("--limit", type=int, help="merge at most this many partitions")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log.info("done: %s", run(args.apply, tuple(args.kind) if args.kind else KINDS, args.limit))


if __name__ == "__main__":
    main()
