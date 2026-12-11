# R2 Class B reads and the account suspensions (2026-12-11)

## What was wrong

- **Accounts.** From 2026-12-10 21:09 UTC X suspended 50 of the 51 scraping accounts (`(64) Your account is suspended`). twscrape 0.20.1 logged these as `Blocked by Cloudflare: 429` and returned empty results, so replies fell from ~150k rows/day to 2.7k and every failed conversation was marked collected. Three more accounts had failed password login ~460 times a day since 2026-12-02; X now answers every password login with `(366) flow name login is currently not accessible`.
- **R2 reads.** ~2.2M GetObject + ~290k HeadObject a day on `kenya-monitor-2027`, against 10M Class B free a month. Measured 2026-12-10 by prefix: raw `posts/` of days that already had a merged file 1.5M, raw `posts/` of the two open days 440k, `embeddings/` + `labels/` 246k, `compact/` 160k. The first was the enrich loop on `cloud`: `kma.db.posts_source()` globbed all ~15k run files and never read `compact/`. Each pass spent 29 of its 30 minutes on that scan.
- **Kenya gate.** No `hatespeech/` row since 2026-11-04 (the hate pass is off on `cloud`: private model, no `HF_TOKEN`). The gate lets unscored tags through, so with nothing scored it passed every tag, and `#jklive`, `#kengnamping` and Thai brand tags were promoted into `type=search`.

## Changes (branch `fix/r2-reads`)

1. `kma.db` sources list R2 and read each closed day from `compact/` (same rule as the collector). `KMA_READ_MERGED=0` turns it off.
2. Enrich looks for pending posts in the last `ENRICH_RECENT_DAYS` (3) days of partitions, with a full scan every `ENRICH_FULL_EVERY_H` (6) hours in batches of `ENRICH_FULL_LIMIT` (5000).
3. `kma.compact` also merges `embeddings/`, `labels/` and `incitement/`.
4. Collector on twscrape 0.21.1: suspended accounts go inactive, failed requests raise and are left unmarked (`kenya_monitor.fetch.drain`), a pass logs in only accounts it added, suspended accounts are never re-logged in. `TWS_TELEMETRY=0`.
5. Collector caches parquet footers and HEAD results for the process lifetime.
6. Keyword promotion pauses while no window post has a hate-speech score. The nine off-topic tags were removed from `dynamic_targets.json` on pi0 (backup `dynamic_targets.json.bak-20261211`).

## Deployed

- pi0 collector at `e5f5050`, 2026-12-11 13:46 UTC. Backup of the previous tree: `~/backups/collector-20261211-pre-tws021.tgz`.
- `cloud` checkout switched to `fix/r2-reads`; enrich container rebuilt. `kma-compact` run by hand for the new kinds.

## Open

- New X accounts: 1 of 54 works. Password login is closed, so only cookie accounts can be added.
- Hate pass: needs `HF_TOKEN` on `cloud` for `tom-h-f/kenya-hatespeech-afroxlmr`. Until then keyword promotion stays paused.
- Merge `fix/r2-reads` to master and move the `cloud` checkout back to master.

## Incident: cloud went offline (2026-12-11 ~14:20 UTC)

While two one-off measurement containers (`-m 3g` each, swap not capped) and a backlog count ran beside the enrich container (3g) and the `kma-compact` run (`MemoryMax=8G`), `cloud` stopped answering on the tailnet. The memory limits summed past its 15 GiB. Recovery needs a reboot from the OVH console. After it is back: check `kma-compact` and the enrich container, and remove image `581bce6c809c` once nothing uses it (disk was at 93%).
