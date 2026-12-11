# v2 daily detector on `cloud`

A systemd oneshot, 03:30 UTC, that runs `kma.v2_daily_run`: window manifest,
text trace, rank, `coord2/kind=daily_*`, `coord2/kind=scores`, then the
freshness gauge. No Modal. The design and the decisions behind it are in
`docs/plans/2026-10-10-cloud-v2-daily.md`.

Live on `cloud` since 2026-10-11 with `--text-trace modal`: the Modal app
`kma-text-trace` (cron 02:30 UTC) builds the trace, this unit ranks.

## Host facts (read-only, 2026-10-10)

| | |
|---|---|
| OS | Debian 13, x86_64, systemd 257 |
| CPU / RAM / swap | 4 vCPU, 15 GiB, 4 GiB swap; the iot stack holds about 1.8 GiB |
| Disk | 31 GB free on `/` |
| Python | system 3.13.5; `uv` is not installed |
| Login user | `tom` (uid 1001, groups `tom`, `sudo`; not in `docker`) |
| Textfile dir | `/opt/iot-cloud/state/textfile`, `debian:debian`, mode 775 |

The textfile directory is the iot stack's node-exporter textfile directory
(`docker-compose.yml` mounts `./state/textfile` read-only at `/textfile`).
`tom` is not in group `debian`, so the unit sets `SupplementaryGroups=debian`:
the group write bit is enough to create `kma_v2_daily.prom`, and the iot
secrets directory (`debian` only, mode 700) stays out of reach.

## Install

```sh
# 1. code: the repo is public, clone over https
git clone https://github.com/tom-h-f/kenya.git ~/kenya-monitor-2027

# 2. uv, once
curl -LsSf https://astral.sh/uv/install.sh | sh        # installs to ~/.local/bin/uv

# 3. dependencies, once (and after a uv.lock change)
cd ~/kenya-monitor-2027/analysis && ~/.local/bin/uv sync --frozen --no-dev

# 4. secrets, by name only; see the table below
sudo install -d -m 0750 -o root -g tom /etc/kma
sudo install -m 0640 -o root -g tom /dev/null /etc/kma/v2-daily.env   # then fill it in

# 5. units
sudo cp deploy/cloud/kma-v2-daily.service deploy/cloud/kma-v2-daily.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now kma-v2-daily.timer
```

The `uv sync` pulls the CPU torch wheel (the `uv.lock` Linux source) and every
other analysis dependency. `INSTALL httpfs` makes DuckDB fetch its httpfs
extension from duckdb.org on the first run, and `uv` reaches PyPI and the
PyTorch CPU index at install time. Those are install-time fetches; at run time
the only contact is R2.

## Env file contract

`/etc/kma/v2-daily.env`, loaded by systemd. Names only; values are not kept in
this repo.

| name | required | meaning |
|---|---|---|
| `R2_ACCOUNT_ID` | yes | R2 account |
| `R2_ACCESS_KEY_ID` | yes | S3 key id; read and write on the bucket |
| `R2_SECRET_ACCESS_KEY` | yes | S3 secret |
| `R2_BUCKET` | no | defaults to `kenya-monitor-2027` |
| `KMA_TEXTFILE_DIR` | set by the unit | directory for `kma_v2_daily.prom` |

The job writes `bench/`, `coord2/kind=textsim`, `coord2/kind=daily_*` and
`coord2/kind=scores`, so the key needs write on those prefixes. Nothing here
needs the X credentials or `ANTHROPIC_API_KEY`.

## Run, logs

```sh
sudo systemctl start kma-v2-daily.service        # a real run now
journalctl -u kma-v2-daily -f                    # logs; the last line is a JSON summary
systemctl list-timers kma-v2-daily.timer
cd ~/kenya-monitor-2027/analysis && uv run --frozen --no-dev python -m kma.v2_daily_run \
    --days 3 --out-dir /tmp/v2-scratch           # a trial: nothing is written to R2
```

The summary carries window id, post rows, per-stage seconds, `peak_rss_mb`,
and the keys written. A re-run on the same day reuses the manifest and text
trace for that window id and writes a new rank.

## Flags

| flag | default | |
|---|---|---|
| `--days` | 21 | window length; `--end` defaults to yesterday UTC |
| `--min-entities` | `coord2.MIN_ENTITIES_PER_USER` (2) | the rolling rank's activity floor |
| `--canary` | off | union the active planted canary into the window |
| `--windowed day\|week` | off | add the windowed pass at `windowed.DETECTION` / `SERIES` |
| `--text-trace` | `modal` | `modal`: reuse the trace the Modal job persisted, rank without text if absent; `local`: embed and build here; `none`: no text |
| `--no-embed` | off | with `--text-trace local`, skip the embed stage |
| `--out-dir` | none | write everything here, nothing to R2 |

To change a flag in production, add it to `ExecStart` in the unit.

## Sizing

Measured 2026-10-10 on a Mac (14 cores, 24 GB, CPU torch, home network to R2),
window ending 2026-10-09. The `cloud` row below is the 4 vCPU x86 box itself.

| window | post rows | wall | peak RSS | text vectors (coverage) | trace edges |
|---|---|---|---|---|---|
| 1 d | 50,031 | 239 s | 4.0 GB | 2,812 (14%) | 84 |
| 3 d | 195,794 | 225 s | 4.1 GB | 7,331 (12%) | 302 |
| 7 d | 455,792 | 283 s | 6.6 GB | 14,396 (12%) | 506 |
| 30 d | 2,469,983 | 802 s | 6.3 GB | 139,995 (24%) | 10,451 |
| 90 d | 5,295,770 | 2,166 s | 13.8 GB | 678,506 (60%) | 137,656 |
| 30 d, on `cloud`, local trace (old default) | n/a | 1,576 s (textsim 587, rank 710) | 11.85 GiB | n/a | 10,451 |
| 21 d, on `cloud`, Modal trace, 2026-10-11 | 1,527,481 | 548 s (networks 445, relevance 45) | 1.98 GB (cgroup peak 2.04 GB) | 380,783 (100%) | 67,837 |

- `MemoryMax=12G` caps the job below the iot stack's needs. On `cloud` the
  30 d window peaked at 11.85 GiB, 0.15 GiB under the cap, at 24% embedding
  coverage, so the default is 21 d. With the trace built on Modal the 21 d run peaked at
  1.98 GB on `cloud` (measured 2026-10-11), well under the cap.
- Memory grows with embedded vectors (about 13 KB each between the 30 d and
  90 d runs) and the pair search is quadratic in them. Embedding coverage was
  12 to 60% when measured; when the enrich backlog clears, a 30 d window holds
  about 584,000 vectors and will exceed 12 GB. A 21 d window needs re-measuring then.
- On this Mac the 90 d pair search ran at 678,506 vectors in 555 s. A 4 vCPU
  x86 host will be slower by a factor that has to be measured on the box.
- `--windowed` added 3.3 GB peak and 36 s on the 7 d window.

## The text trace

Default `--text-trace modal`. The text trace (embed the window's missing
posts, pairwise cosine search) is built by the Modal app `kma-text-trace`
(`analysis/modal_text_trace.py`, 02:30 UTC once its schedule is on) and left in
R2 under `coord2/kind=textsim`, keyed by window id. This host reads it back and
ranks. It holds no Modal credentials and imports no `modal`; R2 is the only
link. The pair search at full embedding coverage does not fit in `MemoryMax`
here, which is why it is not built on this host.

If the trace is not there at 03:30 the run does NOT build one (that is the
out-of-memory). It ranks without text similarity and says so:

- journal: a WARNING, `TEXT TRACE MISSING for window <id>`, with the key
  expected;
- `kind=daily_runs`: `text_trace` is `missing`, `text_threshold` is null (and
  null on the `kind=scores` rows too);
- the gauge file: `kma_v2_daily_text_trace_present 0`;
- `deploy/cloud/verify.sh postrun`: `text trace in the latest run` fails.

The unit still finishes successfully and the freshness gauge still advances:
the accounts are listed and the collector keeps its targets. The next day's
run is unaffected. To fill the day in, run the Modal job by hand
(`modal run modal_text_trace.py`), then re-run the unit: it reuses the
manifest and the trace and writes a new rank.

The Modal job's window must match this host's: it reads `DEFAULT_DAYS` from the
code deployed there, so redeploy `kma-text-trace` when `DEFAULT_DAYS` changes.

Deploy order: turn the Modal schedule on (or run the job by hand each day)
BEFORE this change reaches `cloud`, otherwise every run until then is a
`missing` run. `--text-trace local` in `ExecStart` keeps today's behaviour in
the meantime.

Modal run, 2026-10-11 (A10G, window `daily-2026-10-10-21d`, 100% coverage, 2,402
posts embedded): 380,783 eligible posts, 67,837 day edges, 16,488 users; wall
257 s (embed 116, textsim 109), peak RSS 21.1 GB, GPU peak 6.3 GiB. Spend is
read from `uv run --with modal python -m kma.modal_spend`: kma-text-trace
projected $1.00 a month on the 10-10 bill (scratch runs only); a daily run of
about 260 s on an A10G is the figure to re-read after a week of cron.
The explorer export after the daily peaked at 4,185 MB RSS and the cgroup
reported 4,295,540,736 B against the former `MemoryMax=4G` (4,294,967,296 B): it passed
with no margin, so raise `MemoryMax` if it is ever OOM-killed.

`verify.sh` runs its stages through `systemd-run --pipe` with stdin from `/dev/null`.
Measured 2026-10-11 over non-interactive `ssh cloud`, with a held-open stdin: `postrun`
returns in 5 s and `units` in under 1 s. The "hang" was `preflight`'s `r2 read`, which read
the whole posts glob with `union_by_name` and took 3 min 38 s (a `timeout 120` killed
it silent). It now lists and reads one object: 1.7 s.

## The gauge

After the whole run succeeds the job writes, atomically (temp file in the same
directory, `chmod 644`, rename), `$KMA_TEXTFILE_DIR/kma_v2_daily.prom`:

```
# TYPE kma_v2_daily_last_success_timestamp_seconds gauge
kma_v2_daily_last_success_timestamp_seconds <epoch seconds>
```

A second sample sits in the same file, written in the same atomic rename:

```
# TYPE kma_v2_daily_text_trace_present gauge
kma_v2_daily_text_trace_present <1 if the rank used a text trace, else 0>
```

A failed or killed run leaves the previous file in place, so staleness is the
alert signal. An empty listing is a failure, not a healthy run. A rank without
a text trace is not a failure, so the freshness sample advances and the second
sample is what shows it; an alert on `kma_v2_daily_text_trace_present == 0` is
the iot stack's to add.

## Floors

The rolling rank keeps floor 2. `windowed.DETECTION` (day, 3) and
`windowed.SERIES` (week, 5) are the decided floors for per-day and per-week
windows and apply under `--windowed`. Whether the rolling rank's floor should
move is undecided; see the plan.

## Leads rule and canary

`kma-leads --rule` diffs the daily's community membership against the previous
run and flags new or changed groups held together by something other than
retweeting (`kma.leads_rule`, contract in `docs/analysis/leads.md`). It writes
flagged groups to `leads/platform=x/kind=verdicts/` (private: handles) and
`kma_leads.prom`. `kma.canary_check` plants a synthetic group in memory every
Monday and checks the rule catches it; it writes `kma_canary.prom` and a row
under `leads/platform=x/kind=canary_checks/`. Neither uses a model or a key,
and neither writes to the public bucket or the daily's tables.

Units on `cloud`: `kma-leads.service`, `kma-v2-daily.service.d/leads.conf`,
`kma-canary.service`, `kma-canary.timer`. Both reuse `/etc/kma/v2-daily.env`
and the textfile directory the daily writes to. The alert rules are in the
iot repo, `ops/cloud/rules/grafana-cloud/cloud.yml`.

```sh
sudo cp deploy/cloud/kma-leads.service deploy/cloud/kma-canary.service deploy/cloud/kma-canary.timer /etc/systemd/system/
sudo cp deploy/cloud/kma-v2-daily.service.d/leads.conf /etc/systemd/system/kma-v2-daily.service.d/
sudo systemctl daemon-reload && sudo systemctl enable --now kma-canary.timer
sudo systemctl start kma-leads.service && journalctl -u kma-leads -n 30
cd ~/kenya-monitor-2027/analysis && uv run --frozen --no-dev kma-leads --rule        # dry run, writes nothing
uv run --frozen --no-dev kma-leads alerts --days 2                                   # read what alerted
uv run --frozen --no-dev python -m kma.canary_check                                  # dry canary, writes nothing
```

The leads pass reads two runs' membership and community tables and the last
14 days of verdicts. The canary reruns the daily's rank on the same window, so
it costs what the rank does (`Sizing`) plus planting: `MemoryMax=12G`, never
beside the daily. Measured on `cloud` 2026-11-11, window
`daily-2026-11-10-21d`: about 9.5 min, 7 of them planting (two scans of the
window's posts objects for retweet targets and tag collisions), and the first
run downloads the CPU text encoder from Hugging Face.

The canary's posts have no relevance scores, and an unscored community passes
the Kenya gate, so the canary does not exercise that gate: a gate that
wrongly dropped real groups would not show as a canary miss.

## Public dashboard summary

`kma.dashboard` reads the daily's persisted output and writes one public JSON
blob, `public/summary.json`, to the separate bucket `kenya-monitor-dashboard`.
The kenya.tomfr.net Worker binds that bucket only. The design is in
`docs/plans/2026-10-10-dashboard-v2.md`.

Units on `cloud`: `kma-dashboard.service`, `kma-dashboard.timer`,
`kma-v2-daily.service.d/dashboard.conf`.

| name | file | meaning |
|---|---|---|
| `R2_DASHBOARD_ACCESS_KEY_ID` | `/etc/kma/dashboard.env` | token scoped to `kenya-monitor-dashboard`, Object Read & Write |
| `R2_DASHBOARD_SECRET_ACCESS_KEY` | `/etc/kma/dashboard.env` | its secret |
| `R2_DASHBOARD_BUCKET` | `/etc/kma/dashboard.env` | defaults to `kenya-monitor-dashboard`; the producer refuses `kenya-monitor-2027` |

The read side reuses `/etc/kma/v2-daily.env`.

```sh
sudo install -m 0640 -o root -g tom /dev/null /etc/kma/dashboard.env      # then fill it in
sudo cp deploy/cloud/kma-dashboard.service deploy/cloud/kma-dashboard.timer /etc/systemd/system/
sudo install -d /etc/systemd/system/kma-v2-daily.service.d
sudo cp deploy/cloud/kma-v2-daily.service.d/dashboard.conf /etc/systemd/system/kma-v2-daily.service.d/
sudo systemctl daemon-reload && sudo systemctl enable --now kma-dashboard.timer
sudo systemctl start kma-dashboard.service && journalctl -u kma-dashboard -n 20
cd ~/kenya-monitor-2027/analysis && uv run --frozen --no-dev python -m kma.dashboard --out-dir /tmp/dash   # trial, publishes nothing
```

Runs after every successful daily (`OnSuccess=`) and once at 12:00 UTC. Measured
2026-10-10 on a Mac: 92 s, 344 MB peak, almost all of it footer reads over the
`posts/` prefix. The `cloud` box is not measured; `MemoryMax=1G`.

## Explorer bundle

`kma.explorer_export` reads the daily's persisted tables (`daily_runs`,
`daily_communities`, `daily_members`, and the new `daily_edges` and
`daily_traces`) and the window's posts, and writes the explorer bundle to
`kenya-monitor-dashboard` under `explorer/v1/`. Contract:
`docs/plans/explorer-contract/schema.json`. Design:
`docs/plans/2026-10-10-explorer.md`.

Installed on `cloud` 2026-10-11 (the Worker and site are not deployed). Units: `kma-explorer-export.service`,
`kma-v2-daily.service.d/explorer-export.conf` (adds to the dashboard drop-in; `OnSuccess=` is a list).
The unit is `After=kma-dashboard.service`, `Nice=15`, `IOSchedulingClass=idle`,
`MemoryMax=8G`, `TimeoutStartSec=45min`, retried at most 3 times in an hour. There is no timer: if the daily
fails the previous bundle stays and the manifest's stamp ages.

The daily now writes two more kinds, `daily_edges` (every fused edge, trace mask, largest weight,
shared retweets) and `daily_traces` (trace rows of kept members). A run made before this change has
no edges and the exporter refuses it.

Env: the same two files as the dashboard (`/etc/kma/v2-daily.env`, `/etc/kma/dashboard.env`). No new secret.

```sh
sudo cp deploy/cloud/kma-explorer-export.service /etc/systemd/system/
sudo cp deploy/cloud/kma-v2-daily.service.d/explorer-export.conf /etc/systemd/system/kma-v2-daily.service.d/
sudo systemctl daemon-reload
cd ~/kenya-monitor-2027/analysis && uv run --frozen --no-dev python -m kma.explorer_export --out-dir /tmp/explorer   # trial, publishes nothing
sudo systemctl start kma-explorer-export.service && journalctl -u kma-explorer-export -n 30
```

Safety: the bundle is staged, then checked (contract validator, language lint, id checks) before any
upload. Files under `runs/{run}/` go first, `manifest.json` last, then runs past the 30 kept are pruned.
A failure before the manifest leaves the previous run live. Remove an account by adding its id to
`explorer/denylist.txt`; it is gone from every file on the next run.

### Private views

`--private` adds the leads, canary and lineage files
(`docs/plans/2026-12-01-explorer-refactor.md`). They carry the leads verdicts and the
member ids of past flagged groups, so the flag belongs in `ExecStart` only while
`kenya.tomfr.net` is behind Cloudflare Access (app `kenya`, policy "Tom only", since
2026-12-01). Without it the five views are listed as unavailable and the bundle is as before.

Measured 2026-11-30 on `cloud`, `--out-dir --private --no-text-evidence`, run
`20261130T033002Z` (pre-split partition, 4 kept communities, 1,534 members): wall 454 s,
peak RSS 2,007 MB; verdicts read 0.5 s, canary 0.3 s, 29 earlier runs for lineage 11.5 s.
Private files: `groups/` 1.15 MB (4 details of 9-403 KB), `history/` 0.21 MB (44 verdicts,
30 runs of lineage). Split partition, run `20261201T033002Z` (101 communities, 48 kept),
`--private` with text evidence: wall 696 s, peak about 3.3 GB; `groups/` 1.96 MB
(48 details, largest 128 KB), `history/` 0.21 MB, whole run 36 MB.

### Measured on `cloud` (2026-10-11, `--out-dir`, branch `fix/flagged-cleanup`, 4 vCPU, 15 GiB)

Window `daily-2026-10-10-21d`, run `20261011T092537Z` (a daily written before the template columns, so
`template` is null in that bundle).

| | |
|---|---|
| Exporter wall | 884 s (window 207, collection listing 114, profiles 180, assemble 494 of which profiles 180, safety 57, topics read 3.7) |
| Exporter peak RSS | 5,303 MB (`ru_maxrss`), against the former `MemoryMax=6G`: raised to 8G |
| Bundle | 489 files, 83.2 MB raw, 30.1 MB gzip; slices 17.8 MB of the 40 MB cap (posts 13.3, edges 3.9, accounts 0.46) |
| Topics | 300 of 1,501 window topics listed; 625,935 window posts carry a topic row of the newest fit, 424,869 of them noise; all are kNN-placed (the fit is 2026-09-04) |
| Profiles | 10,560 members, 0 without a profile in the window-dated objects, so the older-object scan read 0 of 7,410 |
| Coverage denominator | 537,039 non-repost window posts with text; embeddings 535,955, relevance 528,378, hatespeech 43,307, incitement 536,888, topics 453,210, labels 45,343 |

Vendor files (DuckDB-WASM 1.29.0 and the core-1.1.1 parquet extension) are uploaded once, not per run:

```sh
cd ~/kenya-monitor-2027/analysis
set -a; . /etc/kma/v2-daily.env; . /etc/kma/dashboard.env; set +a
uv run --frozen --no-dev python -m kma.explorer_vendor --check   # what is missing
uv run --frozen --no-dev python -m kma.explorer_vendor           # upload it, sha256-checked against explorer/vendor.json
```

### Measured (Mac, 14 cores, home link, real R2 reads, `--out-dir`, nothing written to R2; not yet measured on `cloud`)

Window `daily-2026-10-09-21d`, daily tables from a local `rank` run of the same window.

| | |
|---|---|
| Exporter wall | 334 s (window posts 103, collection listing 55, profiles 93, assemble 138, safety 34) |
| Exporter peak RSS | 3.1 GiB (DuckDB `memory_limit` 2 GB); target under 4 GiB, so the margin is thin on a box that also counts page cache |
| Bundle | 154 files, 60.5 MB raw, 11.1 MB gzip. accounts 25.2 / 6.6, evidence 25.8 / 2.1, graph 7.1 / 1.6, hashtags 1.2 / 0.29, search 0.52 / 0.25 (raw / gzip MB) |
| Retention | 30 runs is about 1.8 GB raw (330 MB gzip) at this size |
| Daily `rank` with the edge persistence | 366 s, peak 2.79 GiB; the same rank without it 353 s, peak 2.72 GiB (+63 MB). Edge frame 0.7 s, 11 MB of trace rows held |
| Daily extra writes | `daily_edges` 459,744 rows, `daily_traces` for kept members |

The counts match the inventory: 10,941 accounts, 459,744 fused edges, 46 communities, 16 kept, 10,179
members, 256,691 co-retweet edges inside kept communities (19,095 with shared >= 2). The combined graph
holds 7,013 nodes and 41,846 edges: the default rule over the whole fused graph gives 7,547 and 42,445,
and the difference is edges touching accounts outside kept communities, which the contract keeps out.

`profiles` reads only `authors/` objects dated inside the window (1,894 objects): scanning all of them took
over half an hour and the signed requests expired. All 10,179 members had a snapshot in that range.

## Merged day partitions (`compact/`)

`kma.compact` writes one merged parquet file per closed day partition under `compact/`, for
posts, engagements, authors, follows, metrics and hatespeech. Every original stays where it is:
snapshots and windows pin original keys (`kma.bench`). The merged file is named `files=<n>.parquet`
for the number of run files it was built from, and the pi0 collector reads it only while the day
still holds exactly `n` run files (`kenya_monitor.storage.Storage._view`). `coord2/` and the
ledgers are not merged: `coord2` names a ranking by its file name.

Why: a `union_by_name` read opens every file's footer before it runs. On 2026-12-01 posts held
11,789 run files; binding them took 503 s and 1.17 GB RSS from cloud, and the collector's snowball
step was OOM-killed in its 1 GiB pi0 container on every cycle since at least 2026-11-17.

```sh
sudo cp deploy/cloud/kma-compact.service deploy/cloud/kma-compact.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now kma-compact.timer
cd ~/kenya-monitor-2027/analysis && uv run --frozen --no-dev python -m kma.compact   # dry run: lists what it would write
```

Daily at 01:30 UTC, clear of the 03:30 daily. It merges only days at least two days old, and
deletes nothing but its own merged files once the day they stand for has changed.

## Enrich and compaction

Enrich runs as the compose service `analysis-enrich-1` (`analysis/compose.yaml` plus the host-local
`analysis/docker-compose.override.yaml`, copied from `deploy/cloud/enrich.override.yaml`). It runs
embed, classify and hate; incitement runs on mike-pc. `HF_TOKEN` in `~/kenya-monitor-2027/.env`
reads the private hate model. Each cycle scans the last 3 days for pending posts; every 6 hours it
scans everything, 5,000 at a time. Measured 2026-12-11: a cycle of 3 x 500 posts takes about
15 minutes, of which embedding is about 55 s; peak 2 GiB of the 5 GiB limit.

```sh
cd ~/kenya-monitor-2027/analysis
GIT_SHA=$(git rev-parse --short HEAD) sudo -n --preserve-env=GIT_SHA docker compose up -d --build enrich
```

`kma-compact.timer` (01:30 UTC) merges each closed day of `posts/`, `engagements/`, `authors/`,
`follows/`, `metrics/`, `hatespeech/`, `embeddings/`, `labels/` and `incitement/` into
`compact/<kind>/.../files=<n>.parquet`. Readers in the collector and `kma.db` use a merged file only
while `n` equals the day's raw file count, so a late write sends that day back to raw reads until the
next run. `KMA_DUCKDB_MEMORY_LIMIT=3GB` in the unit: without it the first embeddings merge grew to
8.1 GB and the host swapped for two hours (2026-12-11).

Memory on this 15 GiB host: minecraft 10 GiB limit, enrich 5 GiB (no swap), compact 8 GiB,
v2-daily 12 GiB (peaks about 2 GiB). Do not start one-off containers beside them without a
`--memory-swap` equal to `--memory`.
