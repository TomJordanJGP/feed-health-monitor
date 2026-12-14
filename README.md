# Feed Health Monitor

An employer-level early-warning view of JGP's job feeds. Every hour it records:
- whether each feed XML has been rebuilt recently (and how old it is);
- what changed since the feed's previous version: employers and vacancies added or removed, jobs expired as expected versus removed early;
- which vacancies aren't reaching Jobiqo;
- every client in the client registry with its status there, so an active client whose jobs are in no feed, or an inactive one that still posts, shows up.

The data lands in BigQuery (`site-monitoring-421401.feed_health`), and a small Streamlit dashboard shows it. Slack alerts come later.

## Run it locally

```bash
python3 -m venv venv && venv/bin/pip install -r requirements-dev.txt
cp .env.example .env        # fill in FEED_MAP_URL and JOBIQO_EXPORT_URL
venv/bin/pytest
venv/bin/python -m feed_health.collect --dry-run
venv/bin/python -m feed_health.collect                        # writes to BQ_DATASET (feed_health_dev locally)
venv/bin/streamlit run dashboard/app.py --server.port 8503 --server.address localhost   # http://localhost:8503
```

The dashboard reads the production dataset (`feed_health`, written by the collector Action) unless
`FEED_HEALTH_DASHBOARD_DATASET=feed_health_dev` is set. `--server.address localhost` keeps a local run off the network.

Feed URLs and keys never go in the repo: locally they come from `.env` (see `.env.example`), in the
Action from repository secrets (`FEED_MAP_URL`, `JOBIQO_EXPORT_URL`, `FEED_HEALTH_COLLECTOR_KEY`).

## Clients (from the client registry)

The client registry (BigQuery dataset `client_registry`, or `REGISTRY_DATASET`) is the list of
clients: one per Jobiqo organisation, with a status people set there (active, new, dormant,
merged, dissolved, dissolved but still posting), and the mapping from each source ID (ATS account,
Civil Service code) to a Jobiqo ID. The monitor only reads it: both service accounts have Data
Viewer on it. Two views read it live, so a change there shows on the next page load:

- `v_clients`: one row per client and where its jobs are now: in a feed (a feed employer is the
  client whose Jobiqo ID is its org key's number), only on Jobiqo (an export organisation counts
  through the feed employer it is linked to, or by name when linked to none), last seen in a feed
  on a date, or never seen.
- `v_feed_ids`: ATS accounts in the feeds' latest versions that the registry's mapping doesn't
  have, has pending, or maps to another organisation than the feed's.

The dashboard's Clients tab lists the clients whose jobs contradict their status first (not active
but with jobs; active with none, most recently seen first), then the feed employers that aren't
clients and the feed IDs that don't match. HubSpot was the source until 14 Dec 2026; its old
status rows (scope `hubspot`) remain in `checks`.

## New vacancies per day

Each run stores every Jobiqo listing in the export the first time it sees it (`export_listings`:
Jobiqo's id, the feed's id, the published date, converted from the export's Central European time).
`v_new_vacancies` counts each vacancy once, on the day Jobiqo first published it, under the
imported feed its id appeared in first; listings without a feed id are "Made on Jobiqo". Listings
that share a feed id, and copies of one vacancy in two feeds (the duplicates table), count once.
History before 10 Nov 2026 was copied from JPD's Appcast table, once:

```bash
venv/bin/python -m feed_health.backfill_listings --admin-key ../005_job-performance-dashboard/service_account.json
```

## API usage

The API usage tab shows what Google charges for the APIs JGP uses, in GBP, by API, SKU, project,
API key or caller. It reads one view, `site-monitoring-421401.billing_data.v_api_usage`, which
combines the Cloud Billing exports of both billing accounts and converts euros at Google's own daily
rates. The view's SQL isn't in this repo (it names the billing accounts). The dashboard's service
account needs read access to the `billing_data` dataset. Optional friendly names for API keys go in
the app's Secrets, keyed by the key's last 4 characters:

```toml
[api_usage_names]
AbC1 = "Website location search"
```

## Vertex AI

The Vertex AI tab shows every Gemini call from the Vertex projects (CV parsing in
`site-monitoring-421401`, Profile Matching in `jgp-profile-matching`): calls, failures, tokens and
estimated cost, per minute, hour or day. Billing only goes down to the hour, so the calls come from
Cloud Monitoring (`aiplatform.googleapis.com/publisher/online_serving/model_invocation_count` and
`token_count`), read live. Costs are tokens × the average price Google has billed for that model, and
the tab checks the total against the bill for the days the billing export has finished. The
dashboard's service account needs the **Monitoring Viewer** role on both projects.

## Deploy on Streamlit Community Cloud

1. Give the app its own read-only service account: BigQuery Job User on the project, then
   `venv/bin/python -m feed_health.setup --admin-key <admin key> --dashboard-reader <its email>`
   for read access to the datasets only.
2. New app: this repo, branch `main`, main file `dashboard/app.py`, Python 3.13. Streamlit installs
   `dashboard/requirements.txt`.
3. In the app's Secrets, put that account's key under `[gcp_service_account]`, one `key = "value"` line per field
   of the JSON key file. The dashboard uses it in place of the local key file.
4. Staff only: `dashboard/access.py` signs viewers in with Google and lets in members of a Google Group.
   Add the service account to the group as a plain member (it reads the group's members), and add to
   the Secrets an `[auth]` table (the Google OAuth web client: `redirect_uri` = the app's address +
   `/oauth2callback`, `cookie_secret`, `client_id`, `client_secret`, `server_metadata_url =
   "https://accounts.google.com/.well-known/openid-configuration"`) and `[access]` with
   `group = "<group email>"`. Without them the app refuses everyone. Locally the same tables go in the
   gitignored `.streamlit/secrets.toml`, with `redirect_uri = "http://localhost:8503/oauth2callback"`.

## Adding or removing a feed

Edit `config/feeds.yml`. Feeds are keyed by their XML file name. Each has three flags:
- `collect`: fetch and store it.
- `show`: display it in the dashboard.
- `imported`: whether Jobiqo imports it; only imported feeds count in the all-feeds totals. A feed Jobiqo doesn't import (Tribepad) is still shown, and its jobs missing from Jobiqo count as "not imported" rather than "not reaching Jobiqo".

Every feed in `feed_map.xml` is checked. One without an entry is treated as collected, shown and imported, under its file name, with a "not in config/feeds.yml" note in the status view until it's added.

Staleness thresholds (orange / red hours) are set in `defaults` and can be overridden per feed.

## Layout

| Path | Role |
|---|---|
| `feed_health/feeds.py` | Conditional HTTP fetches, XML parsing, normalisers, content hash |
| `feed_health/logic.py` | Pure logic: version diff, gone-job classification, cross-feed matching, summaries |
| `feed_health/pipeline.py` | One run's results from the fetched feeds (pure, so tests replay it) |
| `feed_health/store.py` | BigQuery tables, views, reads and load-job writes |
| `feed_health/collect.py` | The collector run (`python -m feed_health.collect`) |
| `feed_health/setup.py` | Creates the datasets, grants access, creates tables and views |
| `feed_health/backfill_listings.py` | One-off copy of Jobiqo listing history from JPD into `export_listings` |
| `dashboard/` | Streamlit app (`app.py`) and its tested display logic (`helpers.py`, `api_usage.py`, `vertex.py`) |
| `config/feeds.yml` | Feed membership and staleness thresholds |
| `.github/workflows/collect.yml` | The collector Action |
