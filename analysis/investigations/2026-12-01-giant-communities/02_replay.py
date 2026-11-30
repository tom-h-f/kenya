"""Replay one daily window under every partition variant, with and without a
planted canary. Read-only on R2: nothing is persisted, outputs go to OUT.

    cd analysis && uv run python investigations/2026-12-01-giant-communities/02_replay.py \\
        --end 2026-11-29 [--sizes 5,10,20] [--seeds 0,1,2] [--variants base,B] [--out DIR]

The window must be one the daily already ran (its manifest exists), so
`window.ensure` only reads. Per plant (size 0 = clean graph) the fused graph is
built once, exactly as `v2_daily.rank` builds it; every variant then
partitions that same graph and goes through the production `report`,
template flags and `leads_rule.signals`. The clean graph is also partitioned
at Leiden seeds 0-2, for stability.
"""

from __future__ import annotations

import argparse
import logging
import resource
import sys
import time
from datetime import datetime, timedelta, timezone
from datetime import time as dtime
from itertools import product
from pathlib import Path

import pandas as pd

from kma import (canary, canary_check, coord2, coord2_communities, coord2_run, db,
                 leads_rule, v2_daily, window)

sys.path.insert(0, str(Path(__file__).parent))
from variants import NON_RETWEET, VARIANTS  # noqa: E402

log = logging.getLogger("replay")
HERE = Path(__file__).parent
PLANT_DAYS = canary_check.PLANT_DAYS
LEIDEN_SEEDS_CLEAN = (0, 1, 2)


_check_tags = canary.check_tags_unused


def _warn_tags(con, view) -> None:
    """Production refuses to plant when real posts already carry a canary tag
    (2 do in the October windows). A replay only needs the plant, so it logs."""
    try:
        _check_tags(con, view)
    except ValueError as e:
        log.warning("canary tags: %s - planting anyway", e)


canary.check_tags_unused = _warn_tags


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def own_share(graph, planted: list[str]) -> float | None:
    sub = graph.subgraph([p for p in planted if p in graph])
    labels = [t for _, _, d in sub.edges(data=True) for t in d.get("traces", ())]
    if not labels:
        return None
    return round(sum(t in NON_RETWEET for t in labels) / len(labels), 3)


class Window:
    """One window's inputs, read from R2 once: the posts view cached to local
    parquet, the persisted text trace and the clean graph's relevance shares.
    Canary accounts have no scored posts, so the clean shares are exactly what
    `model_kenya_share` returns with a plant injected."""

    def __init__(self, con, w, manifest, has_text: bool, cache: Path):
        self.con, self.w, self.manifest = con, w, manifest
        self.threshold = v2_daily.TEXT_THRESHOLD if has_text else None
        self.overlap = coord2.TEXT_MIN_OVERLAP if has_text else None
        self.cache = cache
        self.posts: str | None = None
        self.text = (coord2_run.load_textsim(con, w.id, self.threshold, self.overlap)
                     if has_text else None)
        self.kenya = None

    def _local(self, view: str) -> str:
        if self.posts is None:
            if not self.cache.exists():
                t = time.monotonic()
                self.con.execute(f"COPY (SELECT * FROM ({view})) TO '{self.cache}' (FORMAT parquet)")
                log.info("cached posts view -> %s in %.0fs", self.cache, time.monotonic() - t)
            self.posts = f"SELECT * FROM read_parquet('{self.cache}')"
        return self.posts

    def build(self, plant):
        posts = plant.posts if plant is not None else None

        def transform(v: str) -> str:
            local = self._local(v)
            return canary.inject_view(self.con, local, posts) if posts is not None else local

        nets, _, view = coord2_run.snapshot_networks(
            self.con, self.w.id, text_threshold=self.threshold, text_overlap=self.overlap,
            manifest=self.manifest, transform_view=transform, text_edges=self.text,
        )
        if posts is not None:
            extra = canary.text_edges(posts, threshold=self.threshold or 0.85,
                                      overlap=self.overlap)
            if not extra.empty:
                nets["text_similarity"] = pd.concat(
                    [nets.get("text_similarity", pd.DataFrame(columns=extra.columns)), extra],
                    ignore_index=True)
        graph = coord2.fuse(nets)
        glob = coord2.centrality(graph)
        if self.kenya is None:
            if plant is not None:
                raise RuntimeError("build the clean graph first")
            self.kenya = coord2_communities.model_kenya_share(
                self.con, view, [str(n) for n in graph.nodes])
        return graph, glob, self.kenya, view


def judge(con, view, graph, glob, kenya, member: dict):
    original = coord2_communities.communities
    coord2_communities.communities = lambda g, resolution, seed: member
    try:
        rep = coord2_communities.report(graph, glob, kenya=kenya)
    finally:
        coord2_communities.communities = original
    comms = rep.communities
    if len(comms):
        comms = v2_daily.with_template_flags(con, view, rep.members, comms)
    return rep.members, comms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--end", required=True)
    ap.add_argument("--days", type=int, default=21)
    ap.add_argument("--sizes", default="5,10,20")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--clean-only", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    variants = args.variants.split(",")
    sizes = [int(s) for s in args.sizes.split(",") if s]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    args.out.mkdir(parents=True, exist_ok=True)

    con = db.connect()
    w = window.Window.ending(args.end, args.days)
    manifest = window.ensure(w, con=con)
    has_text = v2_daily.text_trace_exists(con, w.id)
    log.info("window %s text_trace=%s", w.id, has_text)
    planted_at = datetime.combine(w.end + timedelta(days=1), dtime(0), tzinfo=timezone.utc)
    since = (planted_at - timedelta(days=PLANT_DAYS)).isoformat()

    win = Window(con, w, manifest, has_text, (args.out / f"posts-{args.end}.parquet").resolve())
    plants = [(0, 0)] + ([] if args.clean_only else list(product(sizes, seeds)))
    rows, flagged_rows = [], []
    for size, cseed in plants:
        t = time.monotonic()
        recent = f"SELECT * FROM ({win.posts}) WHERE created_at >= TIMESTAMPTZ '{since}'"
        plant = (canary.new(con, recent, canary_id=f"gc-{args.end}-{size}-{cseed}", size=size,
                            activity=canary_check.ACTIVITY, days=PLANT_DAYS, now=planted_at,
                            seed=cseed) if size else None)
        graph, glob, kenya, view = win.build(plant)
        build_s = time.monotonic() - t
        log.info("plant size=%d seed=%d: %d nodes, %d edges, %.0fs", size, cseed,
                 graph.number_of_nodes(), graph.number_of_edges(), build_s)
        lseeds = LEIDEN_SEEDS_CLEAN if size == 0 else (0,)
        for name, lseed in product(variants, lseeds):
            t = time.monotonic()
            member = VARIANTS[name](graph, lseed)
            part_s = time.monotonic() - t
            members, comms = judge(con, view, graph, glob, kenya, member)
            judge_s = time.monotonic() - t - part_s
            sig = leads_rule.signals(comms).merge(comms[["community", "size"]], on="community")
            flagged = sig[sig["flagged"]]
            row = {
                "end": args.end, "window_id": w.id, "text_trace": has_text,
                "plant_size": size, "plant_seed": cseed, "variant": name, "leiden_seed": lseed,
                "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
                "communities": len(comms),
                "max_size": int(comms["size"].max()) if len(comms) else 0,
                "n_ge100": int((comms["size"] >= 100).sum()) if len(comms) else 0,
                "kept": int(sig["kept"].sum()),
                "flagged": len(flagged),
                "flagged_sizes": sorted(flagged["size"].astype(int).tolist(), reverse=True),
                "flagged_max": int(flagged["size"].max()) if len(flagged) else 0,
                "partition_s": round(part_s, 1), "judge_s": round(judge_s, 1),
                "build_s": round(build_s, 1), "peak_rss_gib": round(rss_gib(), 2),
            }
            if plant is not None:
                ev = canary_check.evaluate(plant.accounts, members, comms)
                row.update({f"canary_{k}": v for k, v in ev.items() if k != "community"})
                row["canary_own_share"] = own_share(graph, plant.accounts)
            else:
                ids = members.groupby("community")["user_id"].apply(lambda s: sorted(map(str, s)))
                for _, f in flagged.iterrows():
                    flagged_rows.append({
                        "end": args.end, "variant": name, "leiden_seed": lseed,
                        "community": int(f["community"]), "size": int(f["size"]),
                        "non_retweet_share": float(f["non_retweet_share"]),
                        "template": bool(f["template"]), "signals": f["signals"],
                        "members": ids[f["community"]],
                    })
            log.info("%s seed=%d: comms=%d max=%d flagged=%d %s %.0fs+%.0fs", name, lseed,
                     row["communities"], row["max_size"], row["flagged"],
                     f"canary={row.get('canary_detected')} size={row.get('canary_community_size')}"
                     if plant is not None else "", part_s, judge_s)
            rows.append(row)
        pd.DataFrame(rows).to_parquet(args.out / f"replay-{args.end}.parquet")
        pd.DataFrame(flagged_rows).to_parquet(args.out / f"flagged-{args.end}.parquet")
    log.info("done: peak RSS %.2f GiB", rss_gib())


if __name__ == "__main__":
    main()
