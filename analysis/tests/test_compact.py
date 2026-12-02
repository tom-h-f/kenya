from datetime import date

import duckdb

from kma import compact

TODAY = date(2026, 12, 2)
P = "posts/platform=x/type=search"


def test_only_closed_multi_file_partitions_are_merged():
    raw = compact.partitions([
        f"{P}/dt=2026-11-29/run=1.parquet",
        f"{P}/dt=2026-11-29/run=2.parquet",
        f"{P}/dt=2026-11-28/run=1.parquet",          # one file: nothing to gain
        f"{P}/dt=2026-12-01/run=1.parquet",          # yesterday: may still grow
        f"{P}/dt=2026-12-01/run=2.parquet",
        f"{P}/dt=2026-11-30/run=1.parquet",          # two days old: closed
        f"{P}/dt=2026-11-30/run=2.parquet",
        "posts/platform=x/type=search/README",       # not a run file
    ])
    todo, stale = compact.plan(raw, {}, TODAY)
    assert todo == [f"{P}/dt=2026-11-29", f"{P}/dt=2026-11-30"]
    assert stale == []


def test_a_partition_that_gained_files_is_merged_again_and_the_old_copy_goes():
    raw = compact.partitions([f"{P}/dt=2026-11-20/run={i}.parquet" for i in range(3)])
    done = compact.merged([
        f"compact/{P}/dt=2026-11-20/files=2.parquet",
        f"compact/{P}/dt=2026-11-10/files=4.parquet",  # its partition is gone
    ])
    todo, stale = compact.plan(raw, done, TODAY)
    assert todo == [f"{P}/dt=2026-11-20"]
    assert sorted(stale) == [
        f"compact/{P}/dt=2026-11-10/files=4.parquet",
        f"compact/{P}/dt=2026-11-20/files=2.parquet",
    ]


def test_a_current_merge_is_left_alone():
    raw = compact.partitions([f"{P}/dt=2026-11-20/run={i}.parquet" for i in range(3)])
    done = compact.merged([f"compact/{P}/dt=2026-11-20/files=3.parquet"])
    assert compact.plan(raw, done, TODAY) == ([], [])


def test_merging_keeps_every_row_and_the_union_of_columns(tmp_path):
    con = duckdb.connect()
    part = f"{P}/dt=2026-11-20"
    (tmp_path / part).mkdir(parents=True)
    con.execute(f"COPY (SELECT 'a' AS platform_post_id, 1 AS n) TO '{tmp_path}/{part}/run=1.parquet'")
    con.execute(
        f"COPY (SELECT * FROM (VALUES ('b', 2, 'x'), ('c', 3, NULL)) t(platform_post_id, n, extra)) "
        f"TO '{tmp_path}/{part}/run=2.parquet'"
    )
    files = [f"{part}/run=1.parquet", f"{part}/run=2.parquet"]
    (tmp_path / "compact" / part).mkdir(parents=True)

    key = compact.merge_partition(con, part, files, lambda k: f"{tmp_path}/{k}")

    assert key == f"compact/{part}/files=2.parquet"
    rows = con.sql(
        f"SELECT platform_post_id, n, extra, type, dt FROM read_parquet('{tmp_path}/{key}', "
        "hive_partitioning=true) ORDER BY 1"
    ).fetchall()
    assert [r[:3] for r in rows] == [("a", 1, None), ("b", 2, "x"), ("c", 3, None)]
    assert {(r[3], str(r[4])) for r in rows} == {("search", "2026-11-20")}
