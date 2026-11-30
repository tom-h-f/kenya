"""The daily pass: community report, persistence, and the stage order.

No R2 and no Modal: networks are built by hand, tables land in a temp
directory, and the text trace and rank stages are fakes that record calls.
"""

from __future__ import annotations

import itertools
from datetime import date, datetime, timezone

import duckdb
import networkx as nx
import pandas as pd
import pytest

from kma import coord2, coord2_communities, v2_daily, window


def _clique(prefix: str, n: int) -> list[tuple[str, str]]:
    return list(itertools.combinations([f"{prefix}{i}" for i in range(n)], 2))


def _networks() -> dict[str, pd.DataFrame]:
    """Three dense groups joined by one bridge each, plus a pair too small to
    report. Co-retweet for two of them, text for the third."""
    co = _clique("k", 8) + _clique("o", 8) + [("k0", "o0")]
    text = _clique("u", 6) + [("u0", "k1"), ("s0", "s1")]
    return {
        "co_retweet": pd.DataFrame(co, columns=["source", "target"]),
        "text_similarity": pd.DataFrame(text, columns=["source", "target"]),
    }


def _graph() -> tuple[nx.Graph, pd.Series]:
    graph = coord2.fuse(_networks())
    return graph, coord2.centrality(graph)


def _kenya(scored: dict[str, float]) -> pd.DataFrame:
    """`model_kenya_share`'s shape: users absent from `scored` have no score."""
    graph, _ = _graph()
    rows = []
    for node in graph.nodes:
        rows.append({"user_id": node, "posts": 10, "scored": 10 if node[0] in scored else 0,
                     "kenya_model": scored.get(node[0])})
    return pd.DataFrame(rows).set_index("user_id")


def _community_of(rep: coord2_communities.Report, user: str) -> int:
    return int(rep.members.loc[rep.members["user_id"] == user, "community"].iloc[0])


def test_the_groups_come_out_as_communities_and_the_pair_does_not():
    graph, glob = _graph()
    rep = coord2_communities.report(graph, glob, kenya=None, min_size=4)
    assert len(rep.communities) == 3
    assert "s0" not in set(rep.members["user_id"])
    for prefix in "kou":
        ids = {_community_of(rep, f"{prefix}{i}") for i in range(6)}
        assert len(ids) == 1


def test_a_scored_off_domain_community_is_dropped():
    graph, glob = _graph()
    rep = coord2_communities.report(graph, glob, kenya=_kenya({"k": 1.0, "o": 0.0, "u": 1.0}))
    table = rep.communities.set_index("community")
    assert not table.loc[_community_of(rep, "o0"), "kept"]
    assert table.loc[_community_of(rep, "k0"), "kept"]
    assert not set(rep.listed["user_id"]) & {f"o{i}" for i in range(8)}


def test_an_unscored_community_is_kept_and_flagged():
    """The departure from the investigation script: a daily window's newest
    communities are the ones the relevance app has not reached yet, and they
    are the ones a daily run exists to catch."""
    graph, glob = _graph()
    rep = coord2_communities.report(graph, glob, kenya=_kenya({"k": 1.0, "o": 0.0}))
    row = rep.communities.set_index("community").loc[_community_of(rep, "u0")]
    assert row["kept"]
    assert not row["relevance_scored"]


def test_the_budget_and_the_per_group_cap_bind():
    graph, glob = _graph()
    rep = coord2_communities.report(graph, glob, kenya=None, per_group=3, budget=7)
    assert len(rep.listed) == 7
    assert rep.listed.groupby("community").size().max() == 3


def test_every_member_keeps_the_papers_global_score():
    graph, glob = _graph()
    rep = coord2_communities.report(graph, glob, kenya=None)
    got = rep.members.set_index("user_id")["centrality"]
    for user in ("k0", "o3", "u5"):
        assert got[user] == pytest.approx(glob[user])


def _bridged(n: int) -> nx.Graph:
    """Two n-cliques joined by one edge."""
    graph = nx.Graph()
    graph.add_edges_from(_clique("a", n) + _clique("b", n) + [("a0", "b0")])
    return graph


def test_an_oversized_community_is_split_on_its_own_subgraph():
    graph = _bridged(60)
    member = coord2_communities.split(graph, dict.fromkeys(graph.nodes, 0), max_size=100)
    groups = pd.Series(member).groupby(lambda n: n[0]).nunique()
    assert groups.to_dict() == {"a": 1, "b": 1}
    assert member["a1"] != member["b1"]


def test_a_community_under_the_cap_is_left_whole():
    graph = _bridged(60)
    member = coord2_communities.split(graph, dict.fromkeys(graph.nodes, 0), max_size=120)
    assert set(member.values()) == {0}


def test_a_community_leiden_cannot_split_stays_whole_over_the_cap():
    graph = nx.Graph(_clique("c", 30))
    member = coord2_communities.split(graph, dict.fromkeys(graph.nodes, 0), max_size=10)
    assert len(set(member.values())) == 1


def test_the_report_has_no_splittable_community_over_the_cap():
    graph = _bridged(60)
    for _, _, d in graph.edges(data=True):
        d["traces"] = {"co_retweet"}
    glob = coord2.centrality(graph)
    rep = coord2_communities.report(graph, glob, kenya=None, max_size=100)
    assert rep.communities["size"].tolist() == [60, 60]


def _uri(root):
    def uri(key: str) -> str:
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)
    return uri


def _rank(tmp_path, **kw):
    kw.setdefault("templates", False)
    sizes = pd.DataFrame([{"trace": t, "edges": len(e)} for t, e in _networks().items()])
    return v2_daily.rank(
        duckdb.connect(), window.Window(date(2026, 9, 21), 90), relevance=False,
        networks=(_networks(), sizes, "SELECT 1"), uri=_uri(tmp_path),
        now=datetime(2026, 9, 22, 3, 30, tzinfo=timezone.utc), **kw,
    )


def test_rank_writes_every_table_under_the_daily_kinds(tmp_path):
    result = _rank(tmp_path)
    assert set(result.keys) == {"accounts", "communities", "members", "edges", "runs"}
    for name, key in result.keys.items():
        assert key == f"coord2/platform=x/kind=daily_{name}/dt=2026-09-22/run=20260922T033000Z.parquet"
        frame = pd.read_parquet(tmp_path / key)
        assert set(frame["window_id"]) == {"daily-2026-09-21-90d"}
        assert set(frame["run_id"]) == {"20260922T033000Z"}


def test_member_rows_carry_what_leads_compares(tmp_path):
    result = _rank(tmp_path)
    members = pd.read_parquet(tmp_path / result.keys["members"])
    assert set(members["partition"]) == {coord2_communities.PARTITION}
    for col in ("min_entities", "text_threshold", "text_overlap", "window_days"):
        assert col in members.columns
    runs = pd.read_parquet(tmp_path / result.keys["runs"])
    assert runs.iloc[0]["partition"] == coord2_communities.PARTITION


def test_the_run_row_carries_trace_sizes_and_counts(tmp_path):
    result = _rank(tmp_path)
    runs = pd.read_parquet(tmp_path / result.keys["runs"])
    row = runs.iloc[0]
    assert row["edges_co_retweet"] == len(_networks()["co_retweet"])
    assert row["communities"] == 3
    assert row["communities_unscored"] == 3


def test_an_extra_pass_is_persisted_in_the_same_run(tmp_path):
    seen = {}

    def windowed(ctx: v2_daily.PassContext) -> dict[str, pd.DataFrame]:
        seen["window"] = ctx.window.id
        seen["accounts"] = ctx.graph.number_of_nodes()
        return {"windowed": pd.DataFrame({"user_id": ["k0"], "score": [1.0]})}

    result = _rank(tmp_path, extra_passes=[windowed])
    assert seen == {"window": "daily-2026-09-21-90d", "accounts": 24}
    frame = pd.read_parquet(tmp_path / result.keys["windowed"])
    assert list(frame["user_id"]) == ["k0"]


def test_an_extra_pass_cannot_overwrite_a_daily_table(tmp_path):
    with pytest.raises(ValueError, match="collides"):
        _rank(tmp_path, extra_passes=[lambda ctx: {"members": pd.DataFrame()}])


def _manifest(rows: int) -> pd.DataFrame:
    return pd.DataFrame([{"prefix": "posts", "rows": rows}] if rows else
                        [{"prefix": "embeddings", "rows": 1}])


def test_orchestrate_builds_the_text_trace_only_when_missing():
    calls = []
    kw = dict(
        textsim=lambda sid: calls.append(("textsim", sid)) or {"edges": 1},
        rank_fn=lambda w: calls.append(("rank", w.id)) or {"listed": 0},
        con=duckdb.connect(), ensure=lambda w: _manifest(5),
    )
    v2_daily.orchestrate("2026-09-21", 90, trace_exists=lambda sid: False, **kw)
    assert calls == [("textsim", "daily-2026-09-21-90d"), ("rank", "daily-2026-09-21-90d")]
    calls.clear()
    out = v2_daily.orchestrate("2026-09-21", 90, trace_exists=lambda sid: True, **kw)
    assert calls == [("rank", "daily-2026-09-21-90d")]
    assert out["textsim"] == "reused"


def test_orchestrate_refuses_an_empty_window():
    with pytest.raises(RuntimeError, match="no posts"):
        v2_daily.orchestrate(
            "2026-09-21", 90, textsim=lambda sid: {}, rank_fn=lambda w: {},
            con=duckdb.connect(), ensure=lambda w: _manifest(0), trace_exists=lambda sid: True,
        )


def _retweets() -> pd.DataFrame:
    """k0 and k1 retweet three posts together, k0 and k2 one, o0 and k0 none."""
    rows = [("k0", "p1"), ("k0", "p2"), ("k0", "p3"), ("k1", "p1"), ("k1", "p2"), ("k1", "p3"),
            ("k0", "p3"), ("k2", "p3"), ("o0", "p9"), ("k0", "p9")]
    return pd.DataFrame(rows, columns=["user_id", "entity"])


def test_edges_frame_is_one_row_per_pair_with_a_trace_mask():
    nets = {
        "co_retweet": pd.DataFrame({"source": ["k1", "k0", "k2"], "target": ["k0", "k2", "k0"],
                                    "weight": [0.9, 0.5, 0.7]}),
        "co_url": pd.DataFrame({"source": ["k0"], "target": ["k1"], "weight": [0.95]}),
    }
    edges = v2_daily.edges_frame(nets, _retweets()).set_index(["source", "target"])
    assert len(edges) == 2
    both = edges.loc[("k0", "k1")]
    assert both["mask"] == v2_daily.TRACE_BITS["co_retweet"] | v2_daily.TRACE_BITS["co_url"]
    assert both["weight_max"] == pytest.approx(0.95)
    assert both["shared_retweets"] == 3
    assert edges.loc[("k0", "k2")]["shared_retweets"] == 1


def test_a_pair_with_no_retweet_link_shares_zero_and_one_without_rows_is_null():
    nets = {"co_url": pd.DataFrame({"source": ["a"], "target": ["b"], "weight": [0.4]}),
            "co_retweet": pd.DataFrame({"source": ["c"], "target": ["d"], "weight": [0.4]})}
    edges = v2_daily.edges_frame(nets, None).set_index(["source", "target"])
    assert edges.loc[("a", "b")]["shared_retweets"] == 0
    assert pd.isna(edges.loc[("c", "d")]["shared_retweets"])


def test_traces_frame_keeps_only_the_given_members_once():
    rows = {"co_retweet": pd.DataFrame({"user_id": ["k0", "k0", "z9"], "entity": ["p1", "p1", "p1"]}),
            "co_url": pd.DataFrame({"user_id": ["k0"], "entity": ["https://a.example/x"]})}
    got = v2_daily.traces_frame(rows, ["k0", "k1"])
    assert sorted(got["trace"]) == ["co_retweet", "co_url"]
    assert set(got["user_id"]) == {"k0"}


def test_rank_persists_edges_and_the_traces_of_kept_members(tmp_path):
    nets = _networks()
    result = _rank(tmp_path, traces={
        "co_retweet": pd.DataFrame({"user_id": [f"k{i}" for i in range(8)] + ["s0"],
                                    "entity": ["p1"] * 9}),
    })
    edges = pd.read_parquet(tmp_path / result.keys["edges"])
    fused = coord2.fuse(nets)
    assert len(edges) == fused.number_of_edges()
    assert set(edges["run_id"]) == {"20260922T033000Z"}
    clique = edges[edges["source"].str.startswith("k") & edges["target"].str.startswith("k")]
    assert (clique["shared_retweets"].dropna() == 1).all()
    traces = pd.read_parquet(tmp_path / result.keys["traces"])
    assert set(traces["user_id"]) == {f"k{i}" for i in range(8)}


def test_rank_hands_the_trace_sink_to_snapshot_networks(tmp_path, monkeypatch):
    seen = {}

    def fake(con, snapshot, **kw):
        kw["trace_sink"]["co_retweet"] = pd.DataFrame({"user_id": ["k0", "k1"], "entity": ["p", "p"]})
        seen["sink"] = kw["trace_sink"]
        sizes = pd.DataFrame([{"trace": t, "edges": len(e)} for t, e in _networks().items()])
        return _networks(), sizes, "SELECT 1"

    monkeypatch.setattr(v2_daily.coord2_run, "snapshot_networks", fake)
    result = v2_daily.rank(duckdb.connect(), window.Window(date(2026, 9, 21), 90), relevance=False,
                           templates=False, uri=_uri(tmp_path), now=datetime(2026, 9, 22, 3, 30, tzinfo=timezone.utc))
    traces = pd.read_parquet(tmp_path / result.keys["traces"])
    assert sorted(traces["user_id"]) == ["k0", "k1"]
    assert seen["sink"] == {}


def _template_posts() -> pd.DataFrame:
    frame = "use my code for a big discount on your first order at the shop today only"
    rows = [{"user_id": f"k{i}", "post_id": f"t{i}", "is_retweet": False,
             "text": f"{['wow', 'yes', 'look', 'hey', 'now', 'see', 'go', 'ok'][i]} {frame}"}
            for i in range(8)]
    rows += [{"user_id": f"o{i}", "post_id": f"p{i}", "is_retweet": False,
              "text": t} for i, t in enumerate([
        "the county budget debate went on past midnight again",
        "fuel prices are the only thing anyone talks about at the matatu stage",
        "who is funding the new bypass and why was there no tender",
        "teachers strike enters its third week with no deal in sight",
        "my brother says the harvest was poor in the highlands this year",
        "the senate committee will hear from the auditor general on monday",
        "nobody asked residents whether they wanted the market moved",
        "the river is flooding again and the bridge is still not fixed"])]
    rows.append({"user_id": "k0", "post_id": "rt", "is_retweet": True, "text": frame})
    return pd.DataFrame(rows)


def test_rank_flags_a_template_community_and_only_kept_ones(tmp_path):
    con = duckdb.connect()
    con.register("_posts", _template_posts())
    sizes = pd.DataFrame([{"trace": t, "edges": len(e)} for t, e in _networks().items()])
    result = v2_daily.rank(
        con, window.Window(date(2026, 9, 21), 90), relevance=False,
        networks=(_networks(), sizes, "SELECT * FROM _posts"), uri=_uri(tmp_path),
        now=datetime(2026, 9, 22, 3, 30, tzinfo=timezone.utc),
    )
    table = pd.read_parquet(tmp_path / result.keys["communities"])
    members = pd.read_parquet(tmp_path / result.keys["members"])
    k_cid = int(members.loc[members["user_id"] == "k0", "community"].iloc[0])
    o_cid = int(members.loc[members["user_id"] == "o0", "community"].iloc[0])
    by = table.set_index("community")
    assert by.loc[k_cid, "template_label"] == "template_promo"
    assert by.loc[k_cid, "template_rate"] == 1.0
    assert by.loc[k_cid, "template_authors"] == 8
    assert pd.isna(by.loc[o_cid, "template_label"])
    assert by.loc[o_cid, "template_rate"] == 0.0


def test_a_dropped_community_has_no_template_columns_filled(tmp_path):
    con = duckdb.connect()
    con.register("_posts", _template_posts())
    communities = pd.DataFrame({"community": [1, 2], "kept": [True, False]})
    members = pd.DataFrame({"user_id": [f"k{i}" for i in range(8)] + ["o0"],
                            "community": [1] * 8 + [2]})
    out = v2_daily.with_template_flags(con, "SELECT * FROM _posts", members, communities)
    dropped = out[out["community"] == 2].iloc[0]
    assert pd.isna(dropped["template_label"]) and pd.isna(dropped["template_eligible"])
    assert out[out["community"] == 1].iloc[0]["template_label"] == "template_promo"
