"""Score every variant against the gates.

    cd analysis && uv run python investigations/2026-12-01-giant-communities/04_summary.py [OUT]

Alert simulation approximates `leads_rule`: a flagged group alerts unless a
group alerted in the last 14 days, or flagged the day before, shares half its
members (Jaccard >= 0.5). The real rule asks whether the matched predecessor
was flagged; the base row is checked against production's real alert count.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "out"
MEMORY_DAYS = 14
SEEN_JACCARD = 0.5
PUSH_MIN_SIZE = 8
BLOB = 100


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def recovered(group: frozenset, flagged: list[frozenset]) -> bool:
    return any(len(group & f) * 2 >= len(group) and len(f) <= 3 * len(group) for f in flagged)


def simulate(days: dict[str, list[frozenset]]) -> list[dict]:
    alerted: list[tuple[date, frozenset]] = []
    yesterday: list[frozenset] = []
    out = []
    for end in sorted(days):
        today = date.fromisoformat(end)
        recent = [m for d, m in alerted if today - d <= timedelta(days=MEMORY_DAYS)]
        n_small = n_large = 0
        for group in days[end]:
            if any(jaccard(group, o) >= SEEN_JACCARD for o in recent + yesterday):
                continue
            alerted.append((today, group))
            if len(group) >= PUSH_MIN_SIZE:
                n_large += 1
            else:
                n_small += 1
        yesterday = days[end]
        out.append({"end": end, "small": n_small, "large": n_large})
    return out


def main() -> None:
    replay = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("replay-*.parquet"))],
                       ignore_index=True)
    flagged = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("flagged-*.parquet"))],
                        ignore_index=True)
    flagged["set"] = flagged["members"].map(frozenset)
    real = pd.read_parquet(OUT / "real_groups.parquet").drop_duplicates("candidate_id")
    real = real[real["size"] < BLOB]
    variants = list(dict.fromkeys(replay["variant"]))
    pd.set_option("display.width", 200)

    canary = replay[replay["plant_size"] > 0]
    if len(canary):
        print("== canary detected, by plant size (all windows x seeds)")
        print(canary.pivot_table(index="variant", columns="plant_size", values="canary_detected",
                                 aggfunc=lambda s: f"{int(s.sum())}/{len(s)}").reindex(variants))
        print("\n== canary size 20 per window: detected / community size")
        c20 = canary[canary["plant_size"] == 20].assign(
            cell=lambda f: f["canary_detected"].map({True: "Y", False: "n"})
            + f["canary_community_size"].fillna(0).astype(int).astype(str))
        print(c20.pivot_table(index="variant", columns="end", values="cell",
                              aggfunc=" ".join).reindex(variants))

    clean = replay[(replay["plant_size"] == 0) & (replay["leiden_seed"] == 0)]
    print("\n== clean graph, leiden seed 0: per-day flagged count / biggest flagged")
    summary = clean.groupby("variant").agg(
        days=("end", "nunique"),
        flagged_mean=("flagged", "mean"),
        flagged_max_size=("flagged_max", "max"),
        days_flag_gt100=("flagged_max", lambda s: int((s > BLOB).sum())),
        comm_max=("max_size", "max"),
        n_ge100_mean=("n_ge100", "mean"),
        partition_s=("partition_s", "max"),
        judge_s=("judge_s", "max"),
    ).reindex(variants)

    stab = []
    seeded = flagged[flagged["leiden_seed"].isin([0, 1, 2])]
    for (variant, end), f in seeded.groupby(["variant", "end"]):
        ref = f.loc[f["leiden_seed"] == 0, "set"].tolist()
        for s in (1, 2):
            other = f.loc[f["leiden_seed"] == s, "set"].tolist()
            if ref and other:
                stab.append({"variant": variant,
                             "j": sum(max(jaccard(o, r) for r in ref) for o in other) / len(other)})
    if stab:
        summary["seed_jaccard"] = pd.DataFrame(stab).groupby("variant")["j"].mean().round(2)

    rec = {}
    f0 = flagged[flagged["leiden_seed"] == 0]
    for variant in variants:
        hits = total = 0
        for _, g in real.iterrows():
            day = f0[(f0["variant"] == variant) & (f0["end"] == g["end"])]
            if not (clean["end"] == g["end"]).any():
                continue
            total += 1
            hits += recovered(frozenset(g["members"]), day["set"].tolist())
        rec[variant] = f"{hits}/{total}"
    summary["real_recovered"] = pd.Series(rec)

    sims = {}
    for variant in variants:
        days = {end: f0[(f0["variant"] == variant) & (f0["end"] == end)]["set"].tolist()
                for end in sorted(clean["end"].unique())}
        sim = pd.DataFrame(simulate(days))
        sims[variant] = sim
        summary.loc[variant, "alerts_small"] = int(sim["small"].sum())
        summary.loc[variant, "alerts_large"] = int(sim["large"].sum())
    print(summary.round(2).to_string())
    print("\npeak RSS GiB:", replay["peak_rss_gib"].max())
    print("\nproduction alerts over the same ends (base should be close):")
    allreal = pd.read_parquet(OUT / "real_groups.parquet").drop_duplicates("candidate_id")
    allreal = allreal[allreal["end"].isin(set(clean["end"]))]
    print(f"  small={int((allreal['size'] < PUSH_MIN_SIZE).sum())} "
          f"large={int((allreal['size'] >= PUSH_MIN_SIZE).sum())}")


if __name__ == "__main__":
    main()
