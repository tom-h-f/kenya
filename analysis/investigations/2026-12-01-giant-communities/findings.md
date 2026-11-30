# Giant communities: findings

Run 2026-11-30 on cloud (unit `kma-gc-replay`), read-only on R2. Scripts in
this directory; raw output in `out/` (gitignored).

## Why

The 11-30 canary landed whole in a 487-account community and was not flagged:
its text share fell from 0.58 to 0.07 because `report` averages trace shares
over the whole community. The same averaging flagged 787- and 527-account
groups as large alerts on 11-12 and 11-14.

Leiden in `coord2_communities.communities` is plain modularity (gamma 1,
unweighted, 2 iterations) over the whole fused graph. Every one of the 59 daily
runs from 10-10 to 11-30 has 6-18 communities of 100+ accounts (`01_sizes.py`);
the biggest are 470-5,059.

## Setup

- Windows: full grid on 10-19, 10-26 (collection healthy, ~12.5k accounts,
  ~600k edges), 11-12, 11-23, 11-29 (thin, ~3k accounts). Clean graph only on
  every other end from 11-10 to 11-28.
- Canary: `canary.new`, normal activity, sizes 5/10/20, seeds 0-2. On the
  October windows 2 real posts already carry a canary hashtag; production
  refuses to plant there, the replay plants anyway.
- Every variant partitions the same fused graph, then goes through the
  production `report`, template flags and `leads_rule.signals`.
- Gates were fixed before results: canary 20 detected >= 14/15 and on every
  November window; no flagged group over 100; at least 10 of the 12 production
  alerts under 100 accounts recovered on their own day. Push volume reported,
  not gated.

## Results

| variant | canary 5 / 10 / 20 | biggest flagged | days flagging >100 | real recovered | seed Jaccard | push/day | small/day |
|---|---|---|---|---|---|---|---|
| base (prod) | 7 / 4 / **6** of 15 | 991 | 14/22 | 12/12 | 0.75 | 0.2 | 0.5 |
| base_conv | 7 / 6 / 7 | 870 | 15 | 11/12 | 0.79 | | |
| **A50** | 11 / 13 / 15 | 50 | 0 | 12/12 | 0.61 | 5.5 | 2.3 |
| **A100** | 10 / 11 / 15 | 99 | 0 | 12/12 | 0.59 | 4.8 | 0.9 |
| B | 15 / 15 / 15 | 470 | 22 | 9/12 | 0.85 | 2.0 | 1.0 |
| B_A100 | 15 / 15 / 15 | 99 | 0 | 9/12 | 0.72 | 7.8 | 1.8 |
| C_g2 | 9 / 4 / 9 | 872 | 17 | 7/12 | 0.86 | | |
| C_g5 | 8 / 4 / 11 | 801 | 22 | 6/12 | 0.83 | | |
| C_w | 7 / 6 / 7 | 874 | 16 | 9/12 | 0.84 | | |

Push/day and small/day: steady state over 11-17..11-28 from a simulation of
the 14-day memory (`04_summary.simulate`). Base simulates 0.2 pushes/day;
production sent 4 in 19 days, so the approximation holds.

- **Production catches a 20-account canary 6 times in 15.** The three weekly
  passes before 11-30 were luck of the window; both October windows and 11-29
  fail on every seed.
- **A50 and A100 pass every gate.** Ties go to the simpler setting: A100 splits
  less and alerts less.
- B isolates every canary but leaves non-retweet blobs of up to 470 and loses 3
  real groups; capping it (B_A100) fixes the blobs and still loses them.
- Resolution and weighting (C) do not fix it: they shrink some communities and
  merge others, and lose real groups.
- Cost: A100 partition at most 18.5s, peak RSS 3.15 GiB on the October
  windows. Inside the daily's budget.

## What it costs

A100 flags about 20 groups a day against base's 3 and, under the current rule,
would push about 5 a day instead of about 1.5 a week. Of the flagged groups,
none are template-labelled; all pass on non-retweet share alone. Whether they
are campaigns is unlabelled, same as before. The rule's 0.5 share was chosen on
production's partition, where a group had to be big and text-heavy to pass;
small split groups pass it far more easily.

## Blind read of flagged groups (2026-11-30)

`05_dossiers.py` drew a stratified sample of A100-flagged groups from the
11-22, 11-25 and 11-28 windows: 15 dossiers, with no group of 50-99 flagged in
those windows. Each was read with size, share and signals hidden, and the
verdicts were written to `verdicts.csv` before unblinding. These are model
verdicts, not Tom's labels.

| size | groups | scripted | open campaign | media/news | organic |
|---|---|---|---|---|---|
| 4-11 | 7 | 0 | 1 | 0 | 6 |
| 15-23 | 6 | 2 | 2 | 2 | 0 |
| 43-46 | 2 | 0 | 0 | 1 | 1 |

- Scripted: identical reply lines for a Nairobi governor hopeful across
  accounts (#KarauriThePeoplesCaptain x93). One of the two also carries
  paid-style issue hashtags and a betting promo, which reads as an
  influencer-for-hire network.
- Open campaign: Sifuna / Linda Mwananchi hashtag days, and a
  #RemindThem / #FreeTwahaMwaipaya activist group.
- Nothing off-domain: every group was Kenyan politics or news.
- Non-retweet share does not separate anything: 13 of 15 sit at 0.95-1.00.
  Size does, weakly: every coordinated group bar one is 17-23 accounts.

Simulated steady-state alerts (11-17..11-28) under A100: 5.7 a day in total.
Pushes per day by line: 8+ gives 4.8, 15+ gives 3.2, 20+ gives 2.6, and 15-30
gives 1.8.
