from kma import db

P = "posts/platform=x/type=search"
PATTERN = "posts/platform=x/type=*/dt=*/run=*.parquet"


def test_a_current_merge_replaces_its_day_and_other_days_stay_raw():
    raw = [
        f"{P}/dt=2026-11-20/run=1.parquet",
        f"{P}/dt=2026-11-20/run=2.parquet",
        f"{P}/dt=2026-12-10/run=1.parquet",
    ]
    merged = [f"compact/{P}/dt=2026-11-20/files=2.parquet"]
    assert db.resolve_merged(PATTERN, raw, merged) == [
        f"compact/{P}/dt=2026-11-20/files=2.parquet",
        f"{P}/dt=2026-12-10/run=1.parquet",
    ]


def test_a_day_that_gained_a_file_after_its_merge_is_read_raw():
    raw = [f"{P}/dt=2026-11-20/run={i}.parquet" for i in range(3)]
    merged = [f"compact/{P}/dt=2026-11-20/files=2.parquet"]
    assert db.resolve_merged(PATTERN, raw, merged) == raw


def test_keys_outside_the_pattern_are_not_read():
    raw = [
        f"{P}/dt=2026-11-20/run=1.parquet",
        f"{P}/README",
        "incitement/_backlog/platform=x/run=1.parquet",
    ]
    assert db.resolve_merged(PATTERN, raw, []) == [f"{P}/dt=2026-11-20/run=1.parquet"]
    assert db.resolve_merged("posts/platform=x/type=replies/dt=*/run=*.parquet", raw, []) == []


def test_a_failed_listing_falls_back_to_the_glob(monkeypatch):
    def boom(prefix):
        raise OSError("no network")

    monkeypatch.setattr(db, "_list_keys", boom)
    assert db.posts_source("x") == (
        f"read_parquet('r2://{db.BUCKET}/posts/platform=x/type=*/dt=*/run=*.parquet', "
        "union_by_name=true, hive_partitioning=true)"
    )


def test_merged_keys_become_an_explicit_file_list(monkeypatch):
    listings = {
        "posts/platform=x/type=": [f"{P}/dt=2026-11-20/run=1.parquet", f"{P}/dt=2026-11-20/run=2.parquet"],
        "compact/posts/platform=x/type=": [f"compact/{P}/dt=2026-11-20/files=2.parquet"],
    }
    monkeypatch.setattr(db, "_list_keys", listings.__getitem__)
    assert db.posts_source("x") == (
        f"read_parquet(['r2://{db.BUCKET}/compact/{P}/dt=2026-11-20/files=2.parquet'], "
        "union_by_name=true, hive_partitioning=true)"
    )


def test_kinds_that_are_not_merged_keep_the_glob(monkeypatch):
    monkeypatch.setattr(db, "_list_keys", lambda prefix: (_ for _ in ()).throw(AssertionError(prefix)))
    assert db.topics_source("x", "m").startswith("read_parquet('r2://")


def test_since_days_drops_older_partitions():
    raw = [f"{P}/dt=2026-11-20/run=1.parquet", f"{P}/dt=2026-12-10/run=1.parquet"]
    assert db.resolve_merged(PATTERN, raw, [], min_dt="2026-12-07") == [
        f"{P}/dt=2026-12-10/run=1.parquet"
    ]
