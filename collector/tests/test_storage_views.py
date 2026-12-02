"""Storage views narrowed to recent dt partitions (local parquet, no R2)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import duckdb
import pytest

from kenya_monitor.storage import Storage

TODAY = datetime.now(timezone.utc).date()


class _LocalStorage(Storage):
    def __init__(self, root):
        self.cfg = None
        self.con = duckdb.connect()
        self.root = root

    def _uri(self, key: str) -> str:
        return f"{self.root}/{key}"


def _write(root, days_ago: int, post_id: str, target_type: str = "timeline", run: str = "1") -> None:
    dt = (TODAY - timedelta(days=days_ago)).isoformat()
    d = root / f"posts/platform=x/type={target_type}/dt={dt}"
    d.mkdir(parents=True, exist_ok=True)
    duckdb.sql(f"COPY (SELECT '{post_id}' AS platform_post_id) TO '{d}/run={run}.parquet'")


def _ids(storage: Storage, view: str, where: str = "TRUE") -> set[str]:
    return {r[0] for r in storage.con.sql(f"SELECT platform_post_id FROM {view} WHERE {where}").fetchall()}


def test_since_days_opens_only_recent_partitions(tmp_path):
    for days_ago, pid in [(0, "today"), (2, "two"), (4, "four"), (30, "old")]:
        _write(tmp_path, days_ago, pid)
    s = _LocalStorage(tmp_path)

    assert _ids(s, s.posts_view("x")) == {"today", "two", "four", "old"}
    # One day of slack on top of the window, for DuckDB's session timezone.
    assert _ids(s, s.posts_view("x", since_days=2)) == {"today", "two"}
    assert _ids(s, s.posts_view("x", since_days=3)) == {"today", "two", "four"}


def test_an_empty_window_still_binds_and_returns_nothing(tmp_path):
    """No partition inside the window: the newest file stands in so the view
    binds, and the query's own window predicate filters it out. A view that
    failed to bind would read as "no data source" to every probe."""
    _write(tmp_path, 10, "older")
    _write(tmp_path, 20, "oldest")
    s = _LocalStorage(tmp_path)

    view = s.posts_view("x", since_days=2)
    assert _ids(s, view) == {"older"}
    assert _ids(s, view, f"dt >= DATE '{TODAY - timedelta(days=3)}'") == set()


def test_a_prefix_with_no_files_fails_like_the_unnarrowed_glob(tmp_path):
    s = _LocalStorage(tmp_path)
    for view in (s.engagements_view("x"), s.engagements_view("x", since_days=2)):
        with pytest.raises(duckdb.IOException):
            s.con.sql(f"SELECT 1 FROM {view} LIMIT 1").fetchall()



def _merge(root, days_ago: int, n_files: int, post_ids: list[str], target_type: str = "timeline") -> None:
    dt = (TODAY - timedelta(days=days_ago)).isoformat()
    d = root / f"compact/posts/platform=x/type={target_type}/dt={dt}"
    d.mkdir(parents=True, exist_ok=True)
    values = ", ".join(f"('{p}')" for p in post_ids)
    duckdb.sql(
        f"COPY (SELECT * FROM (VALUES {values}) t(platform_post_id)) TO '{d}/files={n_files}.parquet'"
    )


def _files(view: str) -> list[str]:
    return sorted(p.split("/posts/", 1)[1] for p in view.split("'")[1::2] if "/posts/" in p)


def test_a_current_merge_replaces_its_run_files(tmp_path):
    _write(tmp_path, 5, "a")
    _write(tmp_path, 5, "b", run="2")
    _merge(tmp_path, 5, 2, ["a", "b"])
    s = _LocalStorage(tmp_path)

    view = s.posts_view("x")
    assert _files(view) == [f"platform=x/type=timeline/dt={TODAY - timedelta(days=5)}/files=2.parquet"]
    assert _ids(s, view) == {"a", "b"}
    assert {r[0] for r in s.con.sql(f"SELECT type FROM {view}").fetchall()} == {"timeline"}


def test_a_partition_that_changed_since_its_merge_is_read_raw(tmp_path):
    _write(tmp_path, 5, "a")
    _write(tmp_path, 5, "b", run="2")
    _merge(tmp_path, 5, 1, ["a"])
    s = _LocalStorage(tmp_path)
    assert _ids(s, s.posts_view("x")) == {"a", "b"}
    assert all("/run=" in f for f in _files(s.posts_view("x")))


def test_merged_and_raw_days_mix_in_one_windowed_view(tmp_path):
    _write(tmp_path, 3, "old1")
    _write(tmp_path, 3, "old2", run="2")
    _merge(tmp_path, 3, 2, ["old1", "old2"])
    _write(tmp_path, 0, "today")
    s = _LocalStorage(tmp_path)
    assert _ids(s, s.posts_view("x", since_days=3)) == {"old1", "old2", "today"}
    assert _ids(s, s.posts_view("x", since_days=1)) == {"today"}


def test_kinds_named_by_file_are_never_swapped_for_merges(tmp_path):
    s = _LocalStorage(tmp_path)
    assert "dt=*/run=*.parquet" in s.coord2_scores_view("x")
