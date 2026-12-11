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

- pi0 collector at `b46b440` (2026-12-11 20:56 UTC). The first deploy, `e5f5050` at 13:46, kept a DuckDB per `Storage`, so its footer cache lasted one scheduler step; `b46b440` shares one database per process. Backup of the pre-0.21 tree: `~/backups/collector-20261211-pre-tws021.tgz`.
- `cloud` on master `08055bc`: enrich rebuilt with the hate pass on (`HF_TOKEN` in `.env`), `mem_limit` 5g with no swap, DuckDB capped at 1.5 GB. `kma-compact` merged the new kinds (it was OOM-killed once, then finished; now capped at 3 GB).
- Off-topic tags removed from pi0 `dynamic_targets.json` (backup `dynamic_targets.json.bak-20261211`).
- `fix/r2-reads` merged to master; the `cloud` checkout is back on master.

## Measured after

- R2 Class B on the bucket: 80-110k an hour on 12-10 and 12-11 morning; 14-36k an hour from 18:00 on 12-11. In 19:00-21:00, 40k of 67k were raw `posts/` of the two open days (12-10: 353 files, 12-11: 138), which stay raw until the 01:30 merge.
- Enrich cycle: about 15 minutes for 3 x 500 posts, against about 90 minutes before (each pass spent about 29 of 30 minutes scanning).
- Hate: 2.57M post rows from 11-04 to 12-09 were never scored. `tf1` scored a fixed 3,500 a day before that, so full coverage was never the design. The recent window now gets about 500 every 15 minutes, plus 5,000 from the full scan every 6 hours.

## Incident: cloud went offline (2026-12-11 ~14:20 UTC)

While two one-off measurement containers (`-m 3g` each, swap not capped) and a backlog count ran beside the enrich container (3g) and the `kma-compact` run (`MemoryMax=8G`), `cloud` stopped answering on the tailnet. The memory limits summed past its 15 GiB. The kernel log shows `kma-compact` alone grew to 8.1 GB (anon RSS) on an embeddings day and the box swapped from 14:04 until the OOM kill at 15:52; Tom rebooted it from the OVH console. Both jobs are now capped (see Deployed).
