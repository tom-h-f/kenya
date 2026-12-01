"""Private explorer views: what the leads rule flagged, and the evidence behind it.

Built by `kma.explorer_export --private` only. Five files per run:

- `groups/index.json`: every community of the run with the rule's signals and
  the persisted verdict, if one was written for it.
- `groups/g{cid}.json`: per kept community, the wording two or more members
  posted, the originals most members reposted, the links most members shared,
  and each member's latest posts.
- `history/leads.json`: verdict rows of the last `HISTORY_DAYS`, member ids
  included.
- `history/canary.json`: every weekly canary check.
- `history/lineage.json`: every community of the last `LINEAGE_RUNS` runs with
  its best-Jaccard predecessor, so a group can be followed across days.

The leads verdicts are private in the raw bucket (`docs/analysis/leads.md`).
These files carry them into the explorer bundle, which is why they are behind
a flag: the site must be behind a login before they publish.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

import duckdb
import pandas as pd

from kma import canary, leads_rule
from kma import explorer_build as eb
from kma.db import BUCKET

log = logging.getLogger("kma.explorer")

PLATFORM = "x"
HISTORY_DAYS = 30
LINEAGE_RUNS = 30
SAME_GROUP_JACCARD = 0.2
SHARED_PREFIX = 60
SHARED_MIN_CHARS = 20
TOP = 25
MEMBER_POSTS = 5

VERDICTS_GLOB = f"r2://{BUCKET}/leads/platform={PLATFORM}/kind=verdicts/dt=*/*.parquet"
CANARY_GLOB = f"r2://{BUCKET}/leads/platform={PLATFORM}/kind=canary_checks/dt=*/*.parquet"

VIEWS = ("group_index", "group_detail", "leads_history", "canary_history", "lineage_history")
REASON_PRIVATE_OFF = "Private views are off for this bundle: it was built without --private."
REASON_VERDICTS = "The leads verdicts could not be read for this run."
REASON_CANARY = "The canary checks could not be read for this run."
REASON_LINEAGE = "The earlier runs' communities could not be read."


def rule_constants() -> dict:
    return {
        "version": leads_rule.RULE_VERSION,
        "non_retweet_share": float(leads_rule.NON_RETWEET_SHARE),
        "memory_days": int(leads_rule.MEMORY_DAYS),
        "seen_jaccard": float(leads_rule.SEEN_JACCARD),
        "push_min_size": leads_rule.PUSH_MIN_SIZE,
        "push_max_size": leads_rule.PUSH_MAX_SIZE,
    }


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _str(value: Any) -> str | None:
    return None if _missing(value) else str(value)


def _bool(value: Any) -> bool:
    return False if _missing(value) else bool(value)


# --------------------------------------------------------------------------
# Reading.
# --------------------------------------------------------------------------


def read_verdicts(con: duckdb.DuckDBPyConnection, since: datetime) -> pd.DataFrame | None:
    """Verdict rows whose partition day is on or after `since`. None if unreadable."""
    try:
        return con.sql(
            f"""SELECT * EXCLUDE (kind, platform) FROM read_parquet(
                    '{VERDICTS_GLOB}', hive_partitioning=true, union_by_name=true)
                WHERE dt >= DATE '{since.date().isoformat()}'"""
        ).df()
    except duckdb.Error:
        log.exception("leads verdicts unreadable")
        return None


def read_canary_checks(con: duckdb.DuckDBPyConnection) -> pd.DataFrame | None:
    try:
        return con.sql(
            f"SELECT * FROM read_parquet('{CANARY_GLOB}', union_by_name=true) ORDER BY checked_at DESC"
        ).df()
    except duckdb.Error:
        log.exception("canary checks unreadable")
        return None


# --------------------------------------------------------------------------
# Verdicts.
# --------------------------------------------------------------------------


def verdict_of(row: dict, deny: set[str], with_members: bool) -> dict:
    """One persisted verdict row in the contract's shape."""
    out = {
        "listing_run": str(row["listing_run"]),
        "previous_run": _str(row.get("previous_run")),
        "candidate_id": str(row["candidate_id"]),
        "cid": int(row["group"]),
        "status": str(row["status"]),
        "size": int(row["size"]),
        "previous_size": eb.count(row.get("previous_size")),
        "jaccard": eb.num(row.get("jaccard")),
        "joined": eb.count(row.get("joined")),
        "kenya_model": eb.num(row.get("kenya_model")),
        "non_retweet_share": eb.num(row.get("non_retweet_share")),
        "template": _bool(row.get("template")),
        "signals": _str(row.get("rationale")) or "",
        "previously_flagged": _bool(row.get("previously_flagged")),
        "seen_before": _bool(row.get("seen_before")),
        "alert": _bool(row.get("worth_a_look")),
        "band": _str(row.get("band")) or "",
        "mode": _str(row.get("mode")) or "",
        "rule": _str(row.get("rubric")) or "",
        "canary_id": _str(row.get("canary_id")),
        "adjudicated_at": eb.iso(row.get("adjudicated_at")),
    }
    if with_members:
        members = row.get("members")
        ids = [] if members is None or (not hasattr(members, "__len__") and _missing(members)) else list(members)
        out["members"] = sorted(str(m) for m in ids if str(m) not in deny and not canary.is_canary(str(m)))
    return out


def usable_verdicts(verdicts: pd.DataFrame) -> pd.DataFrame:
    """Rows a reader can place: a listing run, a community and a size."""
    need = [c for c in ("listing_run", "group", "size", "candidate_id", "status") if c in verdicts.columns]
    if len(need) < 5:
        return verdicts.iloc[0:0]
    return verdicts.dropna(subset=need)


def latest_per_group(verdicts: pd.DataFrame) -> pd.DataFrame:
    """One verdict per (listing run, community): the newest leads pass wins when it ran twice."""
    if verdicts.empty:
        return verdicts
    order = "adjudicated_at" if "adjudicated_at" in verdicts.columns else "run_id"
    return (verdicts.sort_values(order, ascending=False, na_position="last")
            .drop_duplicates(["listing_run", "group"]).reset_index(drop=True))


def build_leads_history(stamp: dict, verdicts: pd.DataFrame, deny: set[str]) -> dict:
    rows = latest_per_group(usable_verdicts(verdicts))
    rows = rows.sort_values(["listing_run", "size"], ascending=[False, False])
    return {
        "kind": "leads_history", "stamp": stamp, "days": HISTORY_DAYS, "rule": rule_constants(),
        "verdicts": [verdict_of(r, deny, True) for r in rows.to_dict("records")],
    }


# --------------------------------------------------------------------------
# The run's groups.
# --------------------------------------------------------------------------


def build_group_index(stamp: dict, communities: pd.DataFrame, lineages: dict[int, str],
                      verdicts: pd.DataFrame | None, run_id: str, deny: set[str]) -> dict:
    sig = leads_rule.signals(communities).set_index("community")
    mine: dict[int, dict] = {}
    if verdicts is not None:
        rows = latest_per_group(usable_verdicts(verdicts))
        rows = rows[rows["listing_run"].astype(str) == run_id]
        mine = {int(r["group"]): verdict_of(r, deny, False) for r in rows.to_dict("records")}
    shares = [c for c in communities.columns if c.startswith("share_")]
    groups = []
    for rec in communities.sort_values("community").to_dict("records"):
        cid = int(rec["community"])
        s = sig.loc[cid]
        groups.append({
            "cid": cid,
            "lineage": lineages[cid],
            "size": int(rec["size"]),
            "edges": int(rec["edges"]),
            "kept": bool(s["kept"]),
            "kenya_model": eb.num(rec.get("kenya_model")),
            "trace_share": {c.removeprefix("share_"): float(eb.num(rec[c])) for c in shares
                            if not _missing(rec[c])},
            "non_retweet_share": float(s["non_retweet_share"]),
            "template": bool(s["template"]),
            "flagged": bool(s["flagged"]),
            "signals": str(s["signals"]),
            "verdict": mine.get(cid),
        })
    return {"kind": "group_index", "stamp": stamp, "rule": rule_constants(),
            "verdicts_read": verdicts is not None, "groups": groups}


def shared_wording(corpus: eb.Corpus) -> pd.DataFrame:
    """Per kept community: post openings two or more members posted in the window."""
    return corpus.con.execute(
        f"""WITH p AS (
              SELECT m.cid, w.author_id, w.post_id, w.created_at,
                     left(trim(regexp_replace(lower(regexp_replace(w.text, '(https?://\\S+|@\\w+)', '', 'g')),
                                              '\\s+', ' ', 'g')), {SHARED_PREFIX}) AS frame
              FROM _win w JOIN _mem m ON m.id = w.author_id
              WHERE NOT coalesce(w.is_repost, false) AND w.text IS NOT NULL
                AND {corpus._in_window('w.created_at')})
            , g AS (
              SELECT cid, frame, count(DISTINCT author_id) AS accounts, count(*) AS posts,
                     list(DISTINCT author_id ORDER BY author_id) AS ids,
                     arg_min(post_id, created_at) AS example
              FROM p WHERE length(frame) >= {SHARED_MIN_CHARS}
              GROUP BY cid, frame HAVING count(DISTINCT author_id) >= 2)
            SELECT * FROM g
            QUALIFY row_number() OVER (PARTITION BY cid ORDER BY accounts DESC, posts DESC, frame) <= {TOP}"""
    ).df()


def retweeted(corpus: eb.Corpus) -> pd.DataFrame:
    """Per kept community: the originals the most members reposted in the window."""
    return corpus.con.execute(
        f"""WITH a AS (
              SELECT m.cid, w.repost_of_id AS post_id, count(DISTINCT w.author_id) AS members,
                     count(*) AS reposts, arg_min(w.text, w.created_at) AS repost_text
              FROM _win w JOIN _mem m ON m.id = w.author_id
              WHERE coalesce(w.is_repost, false) AND w.repost_of_id IS NOT NULL
                AND {corpus._in_window('w.created_at')}
              GROUP BY 1, 2),
            r AS (SELECT * FROM a QUALIFY row_number() OVER (
                    PARTITION BY cid ORDER BY members DESC, reposts DESC, post_id) <= {TOP})
            SELECT r.*, o.author_id, o.author_handle, o.text AS original_text, o.created_at
            FROM r LEFT JOIN _win o ON o.post_id = r.post_id"""
    ).df()


def shared_links(corpus: eb.Corpus) -> pd.DataFrame:
    corpus._ensure_urls()
    return corpus.con.execute(
        f"""WITH a AS (
              SELECT m.cid, u.url, any_value(u.domain) AS domain,
                     count(DISTINCT u.author_id) AS members, count(DISTINCT u.post_id) AS posts
              FROM _url u JOIN _mem m ON m.id = u.author_id
              GROUP BY 1, 2)
            SELECT * FROM a
            QUALIFY row_number() OVER (PARTITION BY cid ORDER BY members DESC, posts DESC, url) <= {TOP}"""
    ).df()


def build_group_details(stamp: dict, corpus: eb.Corpus, members: pd.DataFrame,
                        lineages: dict[int, str], hidden: set[str] = frozenset()
                        ) -> tuple[dict[str, dict], set[str]]:
    """`groups/g{cid}.json` for every kept community in `members`, and the ids
    of reposted authors named that are not members. Originals in `hidden`
    (posts of denylisted accounts) are left out."""
    sizes = members.groupby("community")["user_id"].nunique().astype(int).to_dict()
    cid_of = dict(zip(members["user_id"].astype(str), members["community"].astype(int)))

    wording = shared_wording(corpus)
    examples = corpus.posts(wording["example"]).set_index("post_id") if len(wording) else pd.DataFrame()
    reposted = retweeted(corpus)
    links = shared_links(corpus)
    recent = corpus.recent()
    recent = recent[recent["rk"] <= MEMBER_POSTS]

    docs: dict[str, dict] = {}
    for cid, size in sorted(sizes.items()):
        docs[f"groups/g{cid}.json"] = {
            "kind": "group_detail", "stamp": stamp, "cid": int(cid), "lineage": lineages[cid],
            "size": int(size), "shared_wording": [], "retweeted": [], "links": [], "member_posts": {},
        }

    for r in wording.sort_values(["cid", "accounts", "posts", "frame"],
                                 ascending=[True, False, False, True]).to_dict("records"):
        doc = docs.get(f"groups/g{int(r['cid'])}.json")
        if doc is None or r["example"] not in examples.index:
            continue
        example = examples.loc[r["example"]]
        doc["shared_wording"].append({
            "frame": r["frame"], "accounts": int(r["accounts"]), "posts": int(r["posts"]),
            "ids": [str(i) for i in r["ids"]],
            "example": eb.post_ref(example.to_dict() | {"post_id": r["example"]}),
        })

    named: set[str] = set()
    for r in reposted.sort_values(["cid", "members", "reposts", "post_id"],
                                  ascending=[True, False, False, True]).to_dict("records"):
        doc = docs.get(f"groups/g{int(r['cid'])}.json")
        if doc is None or str(r["post_id"]) in hidden:
            continue
        in_corpus = not _missing(r.get("author_id"))
        text = r["original_text"] if in_corpus else r["repost_text"]
        author = _str(r.get("author_id"))
        if author is not None and author not in cid_of:
            named.add(author)
        doc["retweeted"].append({
            "post_id": str(r["post_id"]), "members": int(r["members"]), "reposts": int(r["reposts"]),
            "in_corpus": in_corpus, "author_id": author, "author_handle": _str(r.get("author_handle")),
            "text": None if _missing(text) else str(text)[:eb.TEXT_MAX],
            "created_at": eb.iso(r.get("created_at")) if in_corpus else None,
        })

    for r in links.sort_values(["cid", "members", "posts", "url"],
                               ascending=[True, False, False, True]).to_dict("records"):
        doc = docs.get(f"groups/g{int(r['cid'])}.json")
        if doc is None:
            continue
        doc["links"].append({"url": str(r["url"]), "domain": _str(r.get("domain")) or "",
                             "members": int(r["members"]), "posts": int(r["posts"])})

    for r in recent.sort_values(["author_id", "rk"]).to_dict("records"):
        uid = str(r["author_id"])
        doc = docs.get(f"groups/g{cid_of.get(uid)}.json")
        if doc is None:
            continue
        doc["member_posts"].setdefault(uid, []).append(eb.post_ref(pd.Series(r)))
    return docs, named


# --------------------------------------------------------------------------
# Canary and lineage.
# --------------------------------------------------------------------------


def build_canary_history(stamp: dict, checks: pd.DataFrame) -> dict:
    out = []
    for r in checks.to_dict("records"):
        out.append({
            "checked_at": eb.iso(r["checked_at"]), "canary_id": str(r["canary_id"]),
            "window_id": str(r["window_id"]), "rule": _str(r.get("rule")),
            "text_trace": None if _missing(r.get("text_trace")) else bool(r["text_trace"]),
            "planted": int(r["planted"]), "in_graph": int(r["in_graph"]),
            "community": eb.count(r.get("community")), "together": float(r["together"]),
            "community_size": eb.count(r.get("community_size")), "kept": _bool(r.get("kept")),
            "flagged": _bool(r.get("flagged")), "detected": _bool(r.get("detected")),
            "signals": _str(r.get("signals")), "band": _str(r.get("band")),
        })
    out.sort(key=lambda c: c["checked_at"], reverse=True)
    return {"kind": "canary_history", "stamp": stamp, "checks": out}


def member_sets(members: pd.DataFrame, deny: set[str]) -> dict[int, set[str]]:
    out: dict[int, set[str]] = {}
    for c, part in members.groupby("community"):
        ids = {u for u in part["user_id"].astype(str) if u not in deny and not canary.is_canary(u)}
        out[int(c)] = ids
    return out


def best_predecessors(cur: dict[int, set[str]], prev: dict[int, set[str]]
                      ) -> dict[int, tuple[int, float]]:
    """For each current community, the previous one it overlaps most by Jaccard."""
    owner = {u: p for p, ms in prev.items() for u in ms}
    out: dict[int, tuple[int, float]] = {}
    for c, ms in cur.items():
        inter = Counter(owner[u] for u in ms if u in owner)
        best = None
        for p, n in inter.items():
            j = n / (len(ms) + len(prev[p]) - n)
            if best is None or j > best[1] or (j == best[1] and p < best[0]):
                best = (p, j)
        if best is not None:
            out[c] = (best[0], round(best[1], 4))
    return out


def read_lineage_runs(con: duckdb.DuckDBPyConnection, root: str, runs: pd.DataFrame,
                      current: dict, read_table) -> list[dict]:
    """The `LINEAGE_RUNS - 1` runs before `current`, each as run_id, window_end,
    communities and members. A run that cannot be read is skipped."""
    older = runs[runs["computed_at"] < current["computed_at"]].sort_values("computed_at", ascending=False)
    out = []
    for r in older.head(LINEAGE_RUNS - 1).to_dict("records"):
        rid = str(r["run_id"])
        try:
            comms = read_table(con, root, "communities", rid)
            mem = read_table(con, root, "members", rid).astype({"user_id": str})
        except duckdb.Error:
            log.warning("lineage: run %s unreadable, skipped", rid)
            continue
        out.append({"run_id": rid, "window_end": str(r["window_end"])[:10],
                    "communities": comms, "members": mem})
    return out


def build_lineage_history(stamp: dict, runs: list[dict], deny: set[str]) -> dict:
    """`runs` newest first, the current run included."""
    sets = [member_sets(r["members"], deny) for r in runs]
    out = []
    for i, r in enumerate(runs):
        sig = leads_rule.signals(r["communities"]).sort_values("community")
        sizes = r["communities"].set_index("community")["size"]
        preds = best_predecessors(sets[i], sets[i + 1]) if i + 1 < len(runs) else {}
        cids = [int(c) for c in sig["community"]]
        out.append({
            "run_id": r["run_id"], "window_end": r["window_end"],
            "cid": cids,
            "size": [int(sizes[c]) for c in cids],
            "kept": [bool(k) for k in sig["kept"]],
            "flagged": [bool(f) for f in sig["flagged"]],
            "non_retweet_share": [float(s) for s in sig["non_retweet_share"]],
            "previous_cid": [preds[c][0] if c in preds else None for c in cids],
            "jaccard": [preds[c][1] if c in preds else None for c in cids],
        })
    return {"kind": "lineage_history", "stamp": stamp, "min_jaccard": SAME_GROUP_JACCARD, "runs": out}


def history_since(computed_at: Any) -> datetime:
    return pd.Timestamp(computed_at).to_pydatetime() - timedelta(days=HISTORY_DAYS)
