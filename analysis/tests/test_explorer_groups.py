"""The private explorer views on the synthetic world of test_explorer_export."""

from __future__ import annotations

import duckdb
import pandas as pd

from kma import explorer_build as eb
from kma import explorer_export as ex
from kma import explorer_groups as eg
from kma import leads_rule

from test_explorer_export import (
    A, B, D, END, OUTSIDER, RUN_ID, START, _communities, _members, _posts, make_inputs, staged,
)

PREV_RUN = "20261009T031500Z"
OLD_RUN = "20261001T031500Z"
SAME_WORDING = "Water prices went up again today and nobody is saying anything"


def _flagged_communities() -> pd.DataFrame:
    frame = _communities()
    frame.loc[frame["community"] == 1, "share_text_similarity"] = 0.6
    frame.loc[frame["community"] == 1, "share_co_retweet"] = 0.25
    return frame


def _corpus() -> eb.Corpus:
    posts = _posts()
    t = pd.Timestamp(f"{START}T09:00:00Z")
    extra = []
    for k, u in enumerate((B[0], B[1], B[2])):
        extra.append({**posts.iloc[0].to_dict(), "post_id": f"66{k}", "author_id": u,
                      "author_handle": f"h_{u[-3:]}", "created_at": t + pd.Timedelta(minutes=k),
                      "text": f"{SAME_WORDING} https://t.co/x{k} @someone", "is_repost": False,
                      "repost_of_id": None, "in_reply_to_id": None, "hashtags": [], "urls": []})
    posts = pd.concat([posts, pd.DataFrame(extra)], ignore_index=True)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.register("_posts_df", posts)
    con.execute("CREATE TEMP TABLE _win AS SELECT * FROM _posts_df")
    con.unregister("_posts_df")
    return eb.Corpus(con, START, END)


def _verdict(listing_run: str, group: int, members: list[str], *, alert: bool,
             at: str = "2026-10-10T04:00:00Z", status: str = "new") -> dict:
    return {
        "run_id": listing_run, "candidate_id": f"community:{listing_run}:{group}",
        "source": "community", "status": status, "group": group, "size": float(len(members)),
        "previous_size": None, "jaccard": None, "joined": None, "cluster_type": "rule_flagged",
        "kenya_relevant": True, "kenya_model": 0.8, "non_retweet_share": 0.6, "template": False,
        "rationale": "text_similarity=0.60", "previously_flagged": False, "seen_before": False,
        "worth_a_look": alert, "band": "small", "members": members, "canary_id": None,
        "listing_run": listing_run, "previous_run": None, "adjudicator": "rule",
        "rubric": "rule-2026-12-01", "mode": "production", "adjudicated_at": pd.Timestamp(at),
    }


def _verdicts() -> pd.DataFrame:
    return pd.DataFrame([
        _verdict(RUN_ID, 1, B, alert=False, at="2026-10-10T03:59:00Z"),
        _verdict(RUN_ID, 1, B, alert=True, at="2026-10-10T04:10:00Z"),
        _verdict(OLD_RUN, 7, [OUTSIDER, B[0], "9000000000000000777"], alert=True),
    ])


def _canary() -> pd.DataFrame:
    return pd.DataFrame([
        {"canary_id": "check-2026-10-05", "window_id": "daily-2026-10-04-21d", "text_trace": True,
         "rule": "rule-2026-11-11", "planted": 20, "in_graph": 20, "community": 3, "together": 1.0,
         "community_size": 20, "kept": True, "flagged": True, "signals": "text_similarity=0.6",
         "band": "small", "detected": True, "checked_at": pd.Timestamp("2026-10-05T06:00:00Z")},
        {"canary_id": "check-2026-09-28", "window_id": "daily-2026-09-27-21d", "text_trace": True,
         "rule": "rule-2026-11-11", "planted": 20, "in_graph": 0, "community": None, "together": 0.0,
         "community_size": None, "kept": False, "flagged": False, "signals": None, "band": None,
         "detected": False, "checked_at": pd.Timestamp("2026-09-28T06:00:00Z")},
    ])


def _previous_run() -> dict:
    members = pd.DataFrame(
        [{"user_id": u, "community": 5} for u in B[:4]]
        + [{"user_id": u, "community": 6} for u in A + [OUTSIDER]])
    comms = pd.DataFrame([
        {"community": 5, "size": 4, "edges": 4, "share_co_retweet": 0.3,
         "share_text_similarity": 0.7, "kenya_model": 0.8, "kept": True},
        {"community": 6, "size": 7, "edges": 9, "share_co_retweet": 1.0, "kenya_model": 0.9,
         "kept": True},
    ])
    return {"run_id": PREV_RUN, "window_end": "2026-10-08", "communities": comms, "members": members}


def private_inputs(**kw) -> ex.Inputs:
    base = dict(corpus=_corpus(), private=True, verdicts=_verdicts(), canary_checks=_canary(),
                lineage_runs=[_previous_run()])
    inp = make_inputs(**(base | kw))
    inp.daily.communities = _flagged_communities()
    return inp


def test_the_private_bundle_passes_the_contract_and_the_guardrails(tmp_path):
    bundle, manifest = staged(tmp_path, private_inputs())
    ex.assert_explorer_safe(tmp_path, bundle, set())
    for path in ("groups/index.json", "groups/g0.json", "groups/g1.json", "history/leads.json",
                 "history/canary.json", "history/lineage.json"):
        assert path in manifest["files"]
    assert "groups/g2.json" not in manifest["files"]
    assert manifest["unavailable"] == [u for u in manifest["unavailable"]
                                       if u["view"] not in eg.VIEWS]


def test_without_the_flag_the_private_views_are_unavailable(tmp_path):
    bundle, manifest = staged(tmp_path, make_inputs())
    ex.assert_explorer_safe(tmp_path, bundle, set())
    assert not [f for f in manifest["files"] if f.startswith(("groups/", "history/"))]
    off = {u["view"] for u in manifest["unavailable"] if u["reason"] == eg.REASON_PRIVATE_OFF}
    assert off == set(eg.VIEWS)


def test_the_group_index_carries_signals_and_this_runs_verdict(tmp_path):
    bundle, _ = staged(tmp_path, private_inputs())
    groups = {g["cid"]: g for g in bundle.files["groups/index.json"]["groups"]}
    assert groups[1]["flagged"] and groups[1]["non_retweet_share"] == 0.75
    assert groups[1]["verdict"]["alert"] is True
    assert "members" not in groups[1]["verdict"]
    assert groups[0]["verdict"] is None and not groups[0]["flagged"]
    assert not groups[2]["kept"] and not groups[2]["flagged"]
    rule = bundle.files["groups/index.json"]["rule"]
    assert (rule["push_min_size"], rule["push_max_size"]) == (leads_rule.PUSH_MIN_SIZE,
                                                             leads_rule.PUSH_MAX_SIZE)


def test_group_detail_finds_shared_wording_retweets_and_member_posts(tmp_path):
    bundle, _ = staged(tmp_path, private_inputs())
    g1 = bundle.files["groups/g1.json"]
    wording = g1["shared_wording"][0]
    assert wording["accounts"] == 3 and wording["ids"] == sorted(B[:3])
    assert wording["frame"].startswith("water prices went up again")
    assert "http" not in wording["frame"] and "@" not in wording["frame"]
    assert wording["example"]["author_id"] in B

    g0 = bundle.files["groups/g0.json"]
    top = g0["retweeted"][0]
    assert top["post_id"] == "5001" and top["members"] == 3 and top["in_corpus"]
    assert top["author_id"] == OUTSIDER and top["text"] == "original 5001"
    assert OUTSIDER in bundle.extra_authors
    assert g0["links"][0]["url"] == "https://news.example/a" and g0["links"][0]["members"] == 6
    assert set(g0["member_posts"]) == set(A)
    assert all(len(p) <= eg.MEMBER_POSTS for p in g0["member_posts"].values())


def test_leads_history_keeps_the_newest_verdict_per_group_and_drops_denied_ids(tmp_path):
    deny = {"9000000000000000777"}
    bundle, _ = staged(tmp_path, private_inputs(denylist=deny))
    rows = bundle.files["history/leads.json"]["verdicts"]
    assert [(r["listing_run"], r["cid"]) for r in rows] == [(RUN_ID, 1), (OLD_RUN, 7)]
    assert rows[0]["alert"] is True
    assert rows[1]["members"] == sorted([OUTSIDER, B[0]])
    ex.assert_explorer_safe(tmp_path, bundle, deny)


def test_canary_history_is_newest_first_with_nulls_kept(tmp_path):
    bundle, _ = staged(tmp_path, private_inputs())
    checks = bundle.files["history/canary.json"]["checks"]
    assert [c["canary_id"] for c in checks] == ["check-2026-10-05", "check-2026-09-28"]
    assert checks[1]["community"] is None and checks[1]["community_size"] is None


def test_lineage_links_each_community_to_its_best_predecessor(tmp_path):
    bundle, _ = staged(tmp_path, private_inputs())
    runs = bundle.files["history/lineage.json"]["runs"]
    assert [r["run_id"] for r in runs] == [RUN_ID, PREV_RUN]
    now = dict(zip(runs[0]["cid"], zip(runs[0]["previous_cid"], runs[0]["jaccard"])))
    assert now[1] == (5, round(4 / 5, 4))
    assert now[0] == (6, round(6 / 7, 4))
    assert now[2] == (None, None)
    assert runs[1]["flagged"] == [True, False]
    assert runs[1]["previous_cid"] == [None, None]


def test_unreadable_sources_mark_only_their_own_views(tmp_path):
    bundle, manifest = staged(tmp_path, private_inputs(verdicts=None, canary_checks=None))
    ex.assert_explorer_safe(tmp_path, bundle, set())
    assert bundle.files["groups/index.json"]["verdicts_read"] is False
    assert all(g["verdict"] is None for g in bundle.files["groups/index.json"]["groups"])
    missing = {u["view"] for u in manifest["unavailable"]}
    assert {"leads_history", "canary_history"} <= missing
    assert "group_index" not in missing and "lineage_history" not in missing


def test_a_denylisted_authors_original_is_not_listed_as_retweeted(tmp_path):
    bundle, _ = staged(tmp_path, private_inputs(denylist={OUTSIDER}))
    for doc in (bundle.files["groups/g0.json"], bundle.files["groups/g1.json"]):
        assert all(r["post_id"] not in {"5001", "5002", "5003", "5004"} for r in doc["retweeted"])
    ex.assert_explorer_safe(tmp_path, bundle, {OUTSIDER})


def test_best_predecessor_breaks_ties_on_the_lower_id():
    cur = {0: {"a", "b"}}
    prev = {3: {"a", "x"}, 2: {"b", "y"}}
    assert eg.best_predecessors(cur, prev) == {0: (2, round(1 / 3, 4))}


def test_read_lineage_runs_skips_an_unreadable_run():
    runs = pd.DataFrame([
        {"run_id": RUN_ID, "window_end": "2026-10-09", "computed_at": pd.Timestamp("2026-10-10T03:41Z")},
        {"run_id": PREV_RUN, "window_end": "2026-10-08", "computed_at": pd.Timestamp("2026-10-09T03:41Z")},
        {"run_id": OLD_RUN, "window_end": "2026-09-30", "computed_at": pd.Timestamp("2026-10-01T03:41Z")},
    ])

    def read(con, root, kind, rid):
        if rid == OLD_RUN:
            raise duckdb.IOException("gone")
        return _members() if kind == "members" else _communities()

    got = eg.read_lineage_runs(None, "root", runs, runs.iloc[0].to_dict(), read)
    assert [r["run_id"] for r in got] == [PREV_RUN]
    assert D[0] in set(got[0]["members"]["user_id"])
