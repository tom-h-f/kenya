# Explorer refactor: a private tool for what the detector found

Plan, 2026-12-01. Branch `feat/explorer-refactor` in this repo and in
`kenya-tomfr-net`. Replaces the publication framing of
`2026-10-10-explorer.md`; the producer pattern, bucket and Worker stay.

## Why

The explorer was built as a public site. It shows the network and the corpus,
but not what the detector flagged, why, or what happened to a group over time.
The leads verdicts and canary checks live only in the raw bucket and are read
with `kma-leads alerts` on `cloud`. Tom wants one place to answer:

- what was flagged today and why: signals, trace shares, shared wording, what
  the members retweeted
- a group's members and their posts
- the same group across days (lineage, Jaccard)
- alert and canary history
- search by account, hashtag and text
- the raw data, generally

## Current state

Producer `kma.explorer_export` (cloud, after the daily): reads `coord2`
daily tables and the window's posts, builds about 450 JSON files plus five
parquet slices, runs `assert_explorer_safe`, writes to
`kenya-monitor-dashboard/explorer/v1/` with 30 runs retained.

Site: Next 16 on the `kenya-ui` Worker. `/data/*` serves a closed key set
from the bundle. Pages: Overview (public summary), Network, community, account,
hashtags, links, topics, time, query console (DuckDB-WASM over the slices),
search, methodology.

Missing: leads verdicts, alerts, canary, signals per group, history beyond
one-run changes. The landing page is a public summary.

## Data path: keep the static bundle

The private app could read R2 directly instead. It should not:

- A Worker has 128 MB of memory and a request CPU limit, and no native DuckDB.
  The posts a group page needs are spread over hundreds of objects in the window;
  the exporter reads them with DuckDB on `cloud` under a 6 GB cap.
- DuckDB-WASM in the browser over the raw bucket would list and range-read
  those objects per query. `read_profiles` already documents a single scan of
  `authors/` taking over half an hour. Not interactive.
- An R2 binding cannot be scoped to a prefix. Binding `kenya-monitor-2027`
  would expose dossiers, embeddings and everything else, with Access as the
  only barrier.

So: precompute on `cloud`, serve immutable JSON. Each run's bundle is kept for
30 runs, so every page can take `?run=` and show a past day as it was. Ad-hoc
questions go to the query console over the slices, or to DuckDB on `cloud`.

## What changes

### Producer (new module `kma.explorer_groups`)

New files per run, only with `--private` (below):

| file | kind | contents |
|---|---|---|
| `groups/index.json` | `group_index` | every community of the run: size, kept, trace shares, non-retweet share, template, flagged under the rule, signals, verdict (status, alert, seen before, predecessor, Jaccard, band) |
| `groups/g{cid}.json` | `group_detail` | per kept community: shared wording (frames 2+ members posted), originals the members retweeted most, links shared by most members, up to 5 latest posts per member |
| `history/leads.json` | `leads_history` | verdict rows of the last 30 days with member ids, plus the rule's constants |
| `history/canary.json` | `canary_history` | every canary check row |
| `history/lineage.json` | `lineage_history` | per run (last 30): each community's size, kept, flagged, and its best predecessor with Jaccard |

Without `--private` these five views are listed as unavailable and the bundle
is what it was. The flag exists because `kenya.tomfr.net` answered 200 with no
login on 2026-11-30. Cloudflare Access went in front on 2026-12-01 and the unit
now runs with `--private`.

### Site

| route | what |
|---|---|
| `/` | Inbox: today's flagged groups, alerts first; alerts of the last 14 days; last canary |
| `/groups` | every community of a run, sortable, filter flagged or kept |
| `/groups/[cid]?run=` | group detail: signals and trace shares, verdict, lineage across days, shared wording, retweeted originals, links, members with their posts, link to the graph and edge evidence |
| `/accounts/[id]` | as now, plus the flagged groups the account was in |
| `/runs` | per run: communities, kept, flagged, alerts; canary history |
| `/search` | accounts, hashtags, and post text through the console |

Kept as they are: `/network`, `/network/[cid]` (graph and edge evidence),
`/hashtags`, `/links`, `/topics`, `/time`, `/query`. Cut from the nav: the
public overview (moved to `/summary`) and Methodology (footer link). Every page
gets `noindex`.

The data client gains `loadRun(run, ref)`; the Worker already accepts any run in
`manifest.runs`.

## Redaction rules relaxed (private views only)

1. Leads verdicts, which `docs/analysis/leads.md` keeps private, go into the
   bundle: flagged, alert and signals per group, with member ids.
2. `history/leads.json` and `history/lineage.json` may name accounts and
   communities outside the run's kept members, so the id check in
   `assert_explorer_safe` skips them.
3. Group detail quotes up to 5 posts per member, beyond the 10 recent posts the
   account card already had: same kind of content, more of it.

Kept: no per-account hate, incitement, toxicity, deletion or suspension field;
the verdict-word lint; the denylist; dropped communities as counts only; the
raw bucket is never bound to the Worker.

## Open questions for Tom

Defaults picked so work could go on:

1. Is Cloudflare Access going in front of `kenya.tomfr.net`? Default: private
   views are off unless the export runs with `--private`. Turn it on in the unit
   after Access is up.
2. History depth for leads and canary: default 30 days, the run retention.
3. Group detail for dropped communities (below the relevance floor): default no.
4. Posts per member on the group page: default 5 latest, not reposts.
5. Shared wording: default the leads reader's rule (first 60 characters,
   lowercased, links and mentions dropped, 2+ accounts).
6. Lineage: default the best-Jaccard predecessor, shown as the same group at
   0.2 or more (the leads `new` cut).
7. Per-account hate or incitement flags in a private tool: default still out.
8. The public summary page: default moved to `/summary`, out of the nav.
