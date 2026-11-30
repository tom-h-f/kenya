"""Blind dossiers for a stratified sample of groups the split partition flags.

    cd analysis && uv run python investigations/2026-12-01-giant-communities/05_dossiers.py \\
        --ends 2026-11-22,2026-11-25,2026-11-28 [--n 20] [--variant A100]

Reads `02_replay.py`'s `flagged-<end>.parquet` (clean graph, Leiden seed 0)
and the window's posts from R2. Writes `out/dossiers.md` with groups shuffled
and labelled D01.. and no size, share or signal, and `out/dossier_key.parquet`
to unblind after the verdicts are recorded.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import pandas as pd

from kma import bench, coord2, db, window

HERE = Path(__file__).parent
BANDS = [(4, 7), (8, 19), (20, 49), (50, 99)]
MEMBERS_SHOWN = 6
POSTS_PER_MEMBER = 2
CLIP = 220


def clip(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= CLIP else text[:CLIP] + "..."


def sample(flagged: pd.DataFrame, n: int, rng: random.Random) -> pd.DataFrame:
    per_band = n // len(BANDS)
    picks = []
    for lo, hi in BANDS:
        band = flagged[(flagged["size"] >= lo) & (flagged["size"] <= hi)]
        idx = list(band.index)
        rng.shuffle(idx)
        picks += idx[:per_band]
    return flagged.loc[picks]


def dossier(con, view: str, members: list[str], rng: random.Random) -> list[str]:
    con.register("_d_users", pd.DataFrame({"user_id": members}))
    try:
        posts = con.sql(f"""
            SELECT CAST(v.user_id AS VARCHAR) AS user_id, v.post_id, v.text, v.is_retweet,
                   v.retweet_post_id, v.hashtags
            FROM ({view}) v JOIN _d_users u ON u.user_id = CAST(v.user_id AS VARCHAR)
        """).df()
    finally:
        con.unregister("_d_users")
    lines = [f"{len(members)} accounts, {len(posts)} posts in window "
             f"({int(posts['is_retweet'].fillna(False).sum())} retweets)"]
    own = posts[~posts["is_retweet"].fillna(False) & posts["text"].notna()]
    norm = own.assign(key=own["text"].str.lower().str.replace(r"https?://\S+|@\w+|\W+", " ",
                                                               regex=True).str.strip())
    shared = (norm[norm["key"].str.len() > 15].groupby("key")
              .agg(accounts=("user_id", "nunique"), text=("text", "first"))
              .query("accounts >= 2").sort_values("accounts", ascending=False).head(5))
    if len(shared):
        lines.append("Shared wording (accounts posting it):")
        lines += [f"  [{int(r.accounts)}] {clip(r.text)}" for r in shared.itertuples()]
    rts = posts.loc[posts["is_retweet"].fillna(False), "retweet_post_id"].dropna()
    if len(rts):
        top = rts.value_counts().head(4)
        texts = con.sql(f"""SELECT post_id, any_value(text) AS text FROM ({view})
                            WHERE post_id IN ({",".join(repr(str(t)) for t in top.index)})
                            GROUP BY 1""").df().set_index("post_id")["text"]
        lines.append("Most retweeted by the group:")
        lines += [f"  [{c}x] {clip(texts.get(str(pid), '(original not in corpus)'))}"
                  for pid, c in top.items()]
    tags = pd.Series([t.lower() for h in posts["hashtags"].dropna() for t in h])
    if len(tags):
        lines.append("Top hashtags: " + ", ".join(
            f"#{t} ({c})" for t, c in tags.value_counts().head(8).items()))
    shown = rng.sample(members, min(MEMBERS_SHOWN, len(members)))
    lines.append("Sample members' own posts:")
    for m in shown:
        mine = own[own["user_id"] == m]["text"].tolist()
        rng.shuffle(mine)
        for t in mine[:POSTS_PER_MEMBER]:
            lines.append(f"  acct{shown.index(m) + 1}: {clip(t)}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ends", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--variant", default="A100")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    ends = args.ends.split(",")

    flagged = pd.concat([pd.read_parquet(args.out / f"flagged-{e}.parquet") for e in ends],
                        ignore_index=True)
    flagged = flagged[(flagged["variant"] == args.variant) & (flagged["leiden_seed"] == 0)]
    picked = sample(flagged, args.n, rng).reset_index(drop=True)
    order = list(range(len(picked)))
    rng.shuffle(order)
    picked["dossier"] = [f"D{order[i] + 1:02d}" for i in range(len(picked))]

    con = db.connect()
    out = ["# Blind dossiers", "",
           "Groups the split partition flags. No size band, share or signal shown.", ""]
    blocks = {}
    for end, group in picked.groupby("end"):
        w = window.Window.ending(end, 21)
        view = coord2.posts_view(bench.pinned_source(window.ensure(w, con=con), "posts"))
        local = args.out / f"dossier-posts-{end}.parquet"
        if not local.exists():
            con.execute(f"COPY (SELECT * FROM ({view})) TO '{local}' (FORMAT parquet)")
        cached = f"SELECT * FROM read_parquet('{local}')"
        for r in group.itertuples():
            blocks[r.dossier] = dossier(con, cached, list(r.members), rng)
    for d in sorted(blocks):
        out += [f"## {d}", "", *blocks[d], ""]
    (args.out / "dossiers.md").write_text("\n".join(out))
    picked.drop(columns="members").to_parquet(args.out / "dossier_key.parquet")
    print(f"{len(picked)} dossiers -> {args.out / 'dossiers.md'}")


if __name__ == "__main__":
    main()
