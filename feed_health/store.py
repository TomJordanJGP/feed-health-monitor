"""BigQuery: schema, reads and writes for the feed_health dataset.

Writes are load jobs only (never streaming inserts), because rows from a recent streaming
insert can't be deleted, and the crash cleanup below deletes rows. Commit order:
  per new version: version_jobs + employer_checks, then feed_versions (the version marker)
  per run:         jobiqo_gaps, employer_live, duplicates, export_orgs, export_listings;
                   then checks (the run marker, one load job)
Readers go through the markers: a version exists only once it is in feed_versions, and a
run's gaps count only if the run's checks rows exist. Before a version is written, any rows
left under its (deterministic) id by an interrupted run are deleted, so a rerun leaves one copy.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

from google.api_core.exceptions import NotFound
from google.cloud import bigquery
from google.oauth2.service_account import Credentials

from feed_health.config import Settings
from feed_health.feeds import Job
from feed_health.logic import Version
from feed_health.pipeline import CHECK_FIELDS, NON_FEED_SCOPES, LastCheck, RunOutput, SourceState

SCOPES = ["https://www.googleapis.com/auth/bigquery"]

F = bigquery.SchemaField
_TYPES = {"ts": "TIMESTAMP", "str": "STRING", "int": "INT64", "float": "FLOAT64", "bool": "BOOL"}


def _schema(*fields: tuple[str, str] | tuple[str, str, str]) -> list[bigquery.SchemaField]:
    return [F(f[0], _TYPES[f[1]], mode=f[2] if len(f) > 2 else "NULLABLE") for f in fields]


_CHECK_TYPES = {
    "check_ts": "ts", "last_modified": "ts", "build_ts": "ts", "last_build_date": "ts",
    "configured": "bool", "collect": "bool", "show": "bool", "imported": "bool", "rebuilt": "bool", "content_changed": "bool",
    "http_status": "int", "jobs": "int", "employers": "int", "duplicate_ids": "int", "employers_added": "int",
    "employers_removed": "int", "vacancies_added": "int", "vacancies_removed": "int", "not_reaching": "int",
    "errors": "int", "cluster_conflicts": "int", "live": "int", "duplicates": "int",
    "age_hours": "float", "orange_hours": "float", "red_hours": "float", "run_seconds": "float",
}

SCHEMAS: dict[str, list[bigquery.SchemaField]] = {
    "checks": _schema(*((f, _CHECK_TYPES.get(f, "str"), "REQUIRED" if f in ("check_ts", "scope") else "NULLABLE")
                        for f in CHECK_FIELDS)),
    "feed_versions": _schema(
        ("version_id", "str", "REQUIRED"), ("source", "str", "REQUIRED"), ("build_ts", "ts", "REQUIRED"),
        ("last_build_date", "ts"), ("first_seen_ts", "ts"), ("generation", "str"), ("content_hash", "str"),
        ("jobs", "int"), ("employers", "int"), ("prev_version_id", "str")),
    "version_jobs": _schema(
        ("version_id", "str", "REQUIRED"), ("source", "str", "REQUIRED"), ("build_ts", "ts", "REQUIRED"),
        ("job_id", "str", "REQUIRED"), ("reference", "str"), ("org_key", "str"), ("org_name", "str"),
        ("title", "str"), ("url_norm", "str"), ("close_date", "ts"), ("first_seen_ts", "ts"),
        ("ats_org_id", "str")),   # added 2026-10-29: <old_account_id>
    "employer_checks": _schema(
        ("version_id", "str", "REQUIRED"), ("prev_version_id", "str"), ("source", "str", "REQUIRED"),
        ("build_ts", "ts", "REQUIRED"), ("prev_build_ts", "ts"), ("org_key", "str", "REQUIRED"), ("org_name", "str"),
        ("still_showing", "bool"), ("jobs_now", "int"), ("jobs_prev", "int"), ("added", "int"), ("expired", "int"),
        ("moved", "int"), ("removed_unexpected", "int"), ("removed_no_close", "int"), ("rehashed", "int")),
    "jobiqo_gaps": _schema(
        ("check_ts", "ts", "REQUIRED"), ("source", "str", "REQUIRED"), ("org_key", "str"), ("org_name", "str"),
        ("job_id", "str", "REQUIRED"), ("title", "str"), ("first_seen_ts", "ts"), ("close_date", "ts")),
    "employer_live": _schema(
        ("check_ts", "ts", "REQUIRED"), ("source", "str", "REQUIRED"), ("org_key", "str", "REQUIRED"), ("live", "int")),
    "duplicates": _schema(
        ("check_ts", "ts", "REQUIRED"), ("group_id", "str", "REQUIRED"), ("basis", "str"), ("source", "str", "REQUIRED"),
        ("job_id", "str", "REQUIRED"), ("org_key", "str"), ("org_name", "str"), ("title", "str"), ("live", "bool")),
    # The export's employers (its own numbering), linked to a feed employer by shared job IDs.
    "export_orgs": _schema(
        ("check_ts", "ts", "REQUIRED"), ("export_org_id", "str", "REQUIRED"), ("company", "str"), ("jobs", "int"),
        ("site_jobs", "int"), ("org_key", "str"), ("link_share", "float")),
    # Every Jobiqo listing, stored once, the first time the export shows it (history before
    # 2026-11-10 copied from JPD's Appcast table by feed_health.backfill_listings).
    "export_listings": _schema(
        ("entity_id", "str", "REQUIRED"), ("external_id", "str"), ("published_ts", "ts"),
        ("first_seen_ts", "ts", "REQUIRED")),
}
PARTITION_FIELD = {"version_jobs": "build_ts", "jobiqo_gaps": "check_ts", "employer_live": "check_ts",
                   "duplicates": "check_ts", "export_orgs": "check_ts"}
CLUSTER_FIELDS = {"version_jobs": ["source", "org_key"], "jobiqo_gaps": ["source"], "employer_live": ["source"],
                  "duplicates": ["source"], "export_listings": ["entity_id"]}


def client_for(settings: Settings) -> bigquery.Client:
    """Reads use BigQuery's short-query mode (no job is created for small queries), which cuts
    the round trips that dominate an hourly run where nothing changed."""
    creds = Credentials.from_service_account_file(str(settings.credentials_path), scopes=SCOPES) \
        if settings.credentials_path else None
    return bigquery.Client(project=settings.bq_project, credentials=creds, location=settings.bq_location,
                           default_job_creation_mode=bigquery.enums.JobCreationMode.JOB_CREATION_OPTIONAL)


# --------------------------------------------------------------------------- schema

def ensure_schema(client: bigquery.Client, settings: Settings) -> list[str]:
    """Create missing tables, add missing (nullable) columns to existing ones, and (re)create the
    views. Idempotent, so it doubles as the migration; run by `feed_health.setup`, not by every
    collector run (it costs several seconds of API calls). Run it BEFORE deploying code that
    writes new columns, or that code's load jobs fail."""
    done = []
    for name, schema in SCHEMAS.items():
        try:
            existing = client.get_table(settings.table(name))
        except NotFound:
            table = bigquery.Table(settings.table(name), schema=schema)
            if name in PARTITION_FIELD:
                table.time_partitioning = bigquery.TimePartitioning(field=PARTITION_FIELD[name])
            if name in CLUSTER_FIELDS:
                table.clustering_fields = CLUSTER_FIELDS[name]
            client.create_table(table)
            done.append(f"{name} (created)")
            continue
        have = {f.name for f in existing.schema}
        missing = [f for f in schema if f.name not in have]
        if missing:
            existing.schema = [*existing.schema, *missing]
            client.update_table(existing, ["schema"])
            done.append(f"{name} (+{', '.join(f.name for f in missing)})")
        else:
            done.append(name)
    for name, sql in view_sql(settings).items():
        client.query(sql).result()
        done.append(name)
    return done


def new_vacancies_select(t: Callable[[str], str]) -> str:
    """The v_new_vacancies query, over the tables `t` names (the BigQuery test points it at temp tables)."""
    return f"""
-- New vacancies per day (UK time) and feed. Each vacancy counts once: on the day Jobiqo first
-- published it, under the feed it came from. A vacancy is one Jobiqo listing, except that
--   * listings that share a feed id (Jobiqo re-created the listing) are one vacancy, and
--   * copies of one vacancy in two feeds under different ids (the duplicates table: same URL or
--     same reference) are one vacancy, credited to the copy published first.
-- A listing's feed is the imported feed its id appeared in first; listings without a feed id
-- were made on Jobiqo. Days start the day after the monitor's first check, when feed history begins.
WITH feeds AS (
  SELECT scope AS source, label FROM `{t('checks')}`
  WHERE check_ts = (SELECT MAX(check_ts) FROM `{t('checks')}`) AND ENDS_WITH(scope, '.xml') AND imported
),
feed_of AS (
  SELECT v.job_id, ARRAY_AGG(v.source ORDER BY v.first_seen_ts, v.source LIMIT 1)[OFFSET(0)] AS source
  FROM `{t('version_jobs')}` v JOIN feeds f USING (source)
  GROUP BY v.job_id
),
twin AS (
  SELECT job_id, MIN(first_id) AS vacancy_key
  FROM (SELECT job_id, MIN(job_id) OVER (PARTITION BY check_ts, group_id) AS first_id FROM `{t('duplicates')}`)
  GROUP BY job_id
),
listings AS (
  SELECT entity_id, ANY_VALUE(external_id) AS external_id,
         -- <date> is when Jobiqo published it; first sight in the export bounds it (a rare <date> moves later)
         LEAST(MIN(first_seen_ts), COALESCE(MIN(published_ts), MIN(first_seen_ts))) AS published_ts
  FROM `{t('export_listings')}`
  GROUP BY entity_id
),
vacancies AS (
  SELECT ARRAY_AGG(STRUCT(l.published_ts, l.external_id) ORDER BY l.published_ts, l.entity_id LIMIT 1)[OFFSET(0)] AS first
  FROM listings l LEFT JOIN twin t ON t.job_id = l.external_id
  GROUP BY COALESCE(t.vacancy_key, l.external_id, CONCAT('jobiqo:', l.entity_id))
)
SELECT
  DATE(v.first.published_ts, 'Europe/London') AS day,
  CASE WHEN v.first.external_id IS NULL THEN 'Made on Jobiqo'
       ELSE COALESCE(f.label, 'Not in a monitored feed') END AS feed,
  COUNT(*) AS new_vacancies
FROM vacancies v
LEFT JOIN feed_of fo ON fo.job_id = v.first.external_id
LEFT JOIN feeds f ON f.source = fo.source
WHERE DATE(v.first.published_ts, 'Europe/London') >
      (SELECT DATE(MIN(build_ts), 'Europe/London') FROM `{t('feed_versions')}`)
GROUP BY day, feed"""


def _name_key_sql(expr: str) -> str:
    """The client registry's name_key in SQL: lower case, apostrophes dropped, '&' read as
    'and', other punctuation and extra spaces ignored (registry/names.py in the registry repo).
    The registry also keys Client_IDs this way."""
    return (f"TRIM(REGEXP_REPLACE(REPLACE(REGEXP_REPLACE(LOWER(NORMALIZE({expr}, NFKC)), r\"['’‘`´]\", ''), "
            f"'&', ' and '), r'[^a-z0-9]+', ' '))")


def _org_key_id_sql(expr: str) -> str:
    """An org key's number ("jgp:934", "cs:5201"): the Jobiqo ID, as the registry stores it."""
    return f"SAFE_CAST(SPLIT({expr}, ':')[SAFE_OFFSET(1)] AS INT64)"


def clients_select(t: Callable[[str], str], registry: Callable[[str], str]) -> str:
    """The v_clients query, over the tables `t` and `registry` name (the BigQuery test points
    them at temp tables)."""
    name_key, org_key_id = _name_key_sql, _org_key_id_sql
    return f"""
-- One row per client in the client registry (master_client_list):
-- its status there, and where its jobs are now. A feed employer is the client whose Jobiqo ID
-- is its org key's number (Civil Service uses the same numbering). Jobiqo's export numbers
-- organisations its own way: an export organisation counts for a client through the feed
-- employer it is linked to (export_orgs.org_key), or, when it is linked to none, by name.
-- jobs_status: in_feeds (in a shown feed's latest version), jobiqo_only (on the board but in
-- no feed: posted on Jobiqo directly), last_seen (in a feed since the monitor began, not now:
-- see last_in_feed_ts), never_seen.
WITH clients AS (
  SELECT c.*, {name_key('c.jobiqo_org_name')} AS name_key
  FROM `{registry('master_client_list')}` c
),
feed_now AS (
  SELECT {org_key_id('org_key')} AS jobiqo_org_id,
         SUM(jobs_now) AS feed_jobs, SUM(on_jobiqo) AS feed_jobs_on_jobiqo,
         STRING_AGG(DISTINCT label, ', ' ORDER BY label) AS feeds,
         STRING_AGG(DISTINCT org_name, ' / ' ORDER BY org_name) AS feed_names
  FROM `{t('v_employers')}`
  WHERE show AND jobs_now > 0
  GROUP BY 1
),
export_now AS (
  SELECT x.jobs, {org_key_id('x.org_key')} AS linked_id, {name_key('x.company')} AS name_key
  FROM `{t('export_orgs')}` x
  WHERE x.check_ts = (SELECT MAX(check_ts) FROM `{t('export_orgs')}`)
),
unique_names AS (
  SELECT name_key, ANY_VALUE(jobiqo_org_id) AS jobiqo_org_id
  FROM clients GROUP BY name_key HAVING COUNT(*) = 1
),
jobiqo_now AS (
  SELECT jobiqo_org_id, SUM(jobs) AS jobiqo_jobs
  FROM (
    SELECT linked_id AS jobiqo_org_id, jobs FROM export_now WHERE linked_id IS NOT NULL
    UNION ALL
    SELECT u.jobiqo_org_id, x.jobs FROM export_now x JOIN unique_names u USING (name_key)
    WHERE x.linked_id IS NULL
  )
  GROUP BY 1
),
history AS (
  SELECT {org_key_id('org_key')} AS jobiqo_org_id, MAX(build_ts) AS last_in_feed_ts
  FROM `{t('employer_checks')}`
  WHERE jobs_now > 0
  GROUP BY 1
)
SELECT
  c.jobiqo_org_id, c.jobiqo_org_name, c.status, c.status_since, c.output_feed, c.job_boards,
  c.capture_methods, c.client_ids,
  f.feeds, f.feed_names, COALESCE(f.feed_jobs, 0) AS feed_jobs, f.feed_jobs_on_jobiqo,
  COALESCE(j.jobiqo_jobs, 0) AS jobiqo_jobs, h.last_in_feed_ts,
  CASE
    WHEN COALESCE(f.feed_jobs, 0) > 0 THEN 'in_feeds'
    WHEN COALESCE(j.jobiqo_jobs, 0) > 0 THEN 'jobiqo_only'
    WHEN h.last_in_feed_ts IS NOT NULL THEN 'last_seen'
    ELSE 'never_seen'
  END AS jobs_status
FROM clients c
LEFT JOIN feed_now f USING (jobiqo_org_id)
LEFT JOIN jobiqo_now j USING (jobiqo_org_id)
LEFT JOIN history h USING (jobiqo_org_id)"""


def view_sql(settings: Settings) -> dict[str, str]:
    t, registry = settings.table, settings.registry_table
    name_key, org_key_id = _name_key_sql, _org_key_id_sql
    return {
        "v_feed_status": f"""
CREATE OR REPLACE VIEW `{t('v_feed_status')}` AS
-- The latest run's row per scope, with its staleness colour. Colours use the thresholds that
-- were configured at that check; the feed map row is informational (no thresholds).
SELECT
  scope, label, configured, collect, show, imported, check_ts, build_ts, last_build_date, age_hours,
  orange_hours, red_hours,
  CASE
    WHEN error IS NOT NULL THEN 'error'
    WHEN orange_hours IS NULL THEN NULL
    WHEN age_hours IS NULL THEN 'unknown'
    WHEN age_hours > red_hours THEN 'red'
    WHEN age_hours > orange_hours THEN 'orange'
    ELSE 'green'
  END AS status,
  http_status, error, note, jobs, employers, live, duplicates, version_id, rebuilt, content_changed,
  export_status, errors, cluster_conflicts, run_seconds
FROM `{t('checks')}`
WHERE check_ts = (SELECT MAX(check_ts) FROM `{t('checks')}`)""",

        "v_new_vacancies": f"CREATE OR REPLACE VIEW `{t('v_new_vacancies')}` AS\n{new_vacancies_select(t)}",

        "v_summary": f"""
CREATE OR REPLACE VIEW `{t('v_summary')}` AS
-- The latest run's summary: the all-feeds total plus each shown feed that Jobiqo imports. Added and
-- removed compare each feed's latest version (this_version_ts) with the one before it
-- (prev_version_ts); NULL deltas mean the feed has only one version so far.
WITH versions AS (
  SELECT source, build_ts,
         ROW_NUMBER() OVER (PARTITION BY source ORDER BY build_ts DESC, first_seen_ts DESC) AS rn
  FROM `{t('feed_versions')}`
)
SELECT
  c.check_ts, c.scope, c.label,
  c.employers AS employers_total, c.employers_added, c.employers_removed,
  c.jobs AS vacancies_total, c.vacancies_added, c.vacancies_removed,
  c.live, c.not_reaching, c.duplicates, c.export_status,
  cur.build_ts AS this_version_ts, prev.build_ts AS prev_version_ts
FROM `{t('checks')}` c
LEFT JOIN versions cur ON cur.source = c.scope AND cur.rn = 1
LEFT JOIN versions prev ON prev.source = c.scope AND prev.rn = 2
WHERE c.check_ts = (SELECT MAX(check_ts) FROM `{t('checks')}`)
  AND (c.scope = 'ALL' OR (c.collect AND c.show AND c.imported))""",

        "v_employers": f"""
CREATE OR REPLACE VIEW `{t('v_employers')}` AS
-- One row per employer per feed for each feed's latest version (joined through the
-- feed_versions marker), plus employers seen in the last 14 days that are absent now.
-- Jobs missing from Jobiqo count as not_reaching for a feed Jobiqo imports, and as
-- not_imported for one it doesn't (Tribepad): the same gap, but expected there.
WITH run AS (
  SELECT MAX(check_ts) AS ts FROM `{t('checks')}`
),
cfg AS (
  SELECT c.scope AS source, c.label, c.show, c.imported, c.configured
  FROM `{t('checks')}` c, run WHERE c.check_ts = run.ts
),
latest AS (
  SELECT source, version_id, build_ts FROM `{t('feed_versions')}`
  WHERE TRUE
  QUALIFY ROW_NUMBER() OVER (PARTITION BY source ORDER BY build_ts DESC, first_seen_ts DESC) = 1
),
current_rows AS (
  SELECT e.* FROM `{t('employer_checks')}` e JOIN latest l USING (source, version_id)
),
gaps AS (
  SELECT g.source, g.org_key, COUNT(*) AS not_reaching
  FROM `{t('jobiqo_gaps')}` g, run
  WHERE g.check_ts = run.ts
  GROUP BY 1, 2
),
live AS (
  SELECT el.source, el.org_key, el.live AS on_jobiqo
  FROM `{t('employer_live')}` el, run
  WHERE el.check_ts = run.ts
),
seen AS (
  SELECT vj.source, vj.org_key, ANY_VALUE(vj.org_name) AS org_name, MAX(vj.build_ts) AS last_seen_ts
  FROM `{t('version_jobs')}` vj
  JOIN `{t('feed_versions')}` fv USING (version_id)
  WHERE vj.build_ts >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 14 DAY)
  GROUP BY 1, 2
)
SELECT
  cfg.label, r.source, r.org_key, r.org_name, r.still_showing,
  IF(r.still_showing, NULL, s.last_seen_ts) AS last_seen_ts,
  r.jobs_prev, r.jobs_now, live.on_jobiqo, r.added, r.expired, r.removed_unexpected, r.removed_no_close,
  r.moved, r.rehashed,
  IF(cfg.imported, COALESCE(g.not_reaching, 0), NULL) AS not_reaching,
  IF(cfg.imported, NULL, COALESCE(g.not_reaching, 0)) AS not_imported,
  r.build_ts AS this_check_ts, r.prev_build_ts AS last_check_ts,
  cfg.show, cfg.imported, cfg.configured
FROM current_rows r
LEFT JOIN seen s USING (source, org_key)
LEFT JOIN gaps g USING (source, org_key)
LEFT JOIN live USING (source, org_key)
LEFT JOIN cfg USING (source)
UNION ALL
SELECT
  cfg.label, s.source, s.org_key, s.org_name, FALSE, s.last_seen_ts,
  NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
  NULL, NULL, l.build_ts, NULL,
  cfg.show, cfg.imported, cfg.configured
FROM seen s
JOIN latest l USING (source)
LEFT JOIN current_rows r USING (source, org_key)
LEFT JOIN cfg USING (source)
WHERE r.org_key IS NULL""",

        "v_duplicates": f"""
CREATE OR REPLACE VIEW `{t('v_duplicates')}` AS
-- The latest run's vacancies listed in two or more shown, imported feeds: one row per copy.
-- Each copy that Jobiqo imports is a separate advert on the board (live = TRUE).
WITH run AS (
  SELECT MAX(check_ts) AS ts FROM `{t('checks')}`
),
cfg AS (
  SELECT c.scope AS source, c.label FROM `{t('checks')}` c, run WHERE c.check_ts = run.ts
)
SELECT d.group_id, d.basis, d.source, cfg.label, d.job_id, d.org_key, d.org_name, d.title, d.live, d.check_ts
FROM `{t('duplicates')}` d
JOIN run ON d.check_ts = run.ts
LEFT JOIN cfg USING (source)""",

        "v_clients": f"CREATE OR REPLACE VIEW `{t('v_clients')}` AS\n{clients_select(t, registry)}",

        "v_feed_ids": f"""
CREATE OR REPLACE VIEW `{t('v_feed_ids')}` AS
-- ATS accounts (a job's old_account_id) in a shown feed's latest version that disagree with the
-- client registry's mapping ({settings.registry_dataset}.master_client_mapping, Client_ID):
-- problem = not_in_registry (no mapping row has it), pending (its row has no Jobiqo ID yet) or
-- maps_elsewhere (the registry maps it to another Jobiqo ID than the feed's organisation).
-- Only those are listed: an empty view means every account agrees.
WITH run AS (
  SELECT MAX(check_ts) AS ts FROM `{t('checks')}`
),
cfg AS (
  SELECT c.scope AS source, c.label FROM `{t('checks')}` c, run WHERE c.check_ts = run.ts AND c.show
),
latest AS (
  SELECT source, version_id, build_ts FROM `{t('feed_versions')}`
  WHERE TRUE
  QUALIFY ROW_NUMBER() OVER (PARTITION BY source ORDER BY build_ts DESC, first_seen_ts DESC) = 1
),
feed AS (
  SELECT vj.source, cfg.label, vj.ats_org_id, vj.org_key, ANY_VALUE(vj.org_name) AS org_name, COUNT(*) AS jobs
  FROM `{t('version_jobs')}` vj
  JOIN latest l ON l.source = vj.source AND l.version_id = vj.version_id AND l.build_ts = vj.build_ts
  JOIN cfg ON cfg.source = vj.source
  WHERE COALESCE(vj.ats_org_id, '') != '' AND vj.org_key != 'none:'
  GROUP BY 1, 2, 3, 4
),
mapping AS (
  SELECT {name_key('client_id')} AS client_key, ANY_VALUE(jobiqo_org_id) AS jobiqo_org_id,
         ANY_VALUE(jobiqo_org_name) AS jobiqo_org_name, ANY_VALUE(capture_method) AS capture_method
  FROM `{registry('master_client_mapping')}`
  WHERE status != 'retired' AND COALESCE(client_id, '') != ''
  GROUP BY 1
)
SELECT
  f.label, f.source, f.ats_org_id, f.org_key, f.org_name, f.jobs,
  m.jobiqo_org_id AS registry_jobiqo_org_id, m.jobiqo_org_name AS registry_jobiqo_org_name, m.capture_method,
  CASE
    WHEN m.client_key IS NULL THEN 'not_in_registry'
    WHEN m.jobiqo_org_id IS NULL THEN 'pending'
    ELSE 'maps_elsewhere'
  END AS problem
FROM feed f
LEFT JOIN mapping m ON m.client_key = {name_key('f.ats_org_id')}
WHERE m.client_key IS NULL OR m.jobiqo_org_id IS NULL OR m.jobiqo_org_id != {org_key_id('f.org_key')}""",
    }


# --------------------------------------------------------------------------- reads

def read_state(client: bigquery.Client, settings: Settings
               ) -> tuple[dict[str, SourceState], int | None, frozenset[str]]:
    """Everything the next run needs: each source's latest two committed versions (with jobs)
    and its last check row; the previous Jobiqo export job count; the Jobiqo listings already
    stored."""
    t = settings.table
    with ThreadPoolExecutor(max_workers=3) as pool:  # independent reads: run them side by side
        listings_future = pool.submit(lambda: frozenset(
            r["entity_id"] for r in client.query_and_wait(f"SELECT entity_id FROM `{t('export_listings')}`")))
        versions_future = pool.submit(lambda: list(client.query_and_wait(f"""
            SELECT * FROM `{t('feed_versions')}` WHERE TRUE
            QUALIFY ROW_NUMBER() OVER (PARTITION BY source ORDER BY build_ts DESC, first_seen_ts DESC) <= 2
        """)))
        checks_future = pool.submit(lambda: list(client.query_and_wait(f"""
            SELECT * FROM `{t('checks')}` WHERE TRUE
            QUALIFY ROW_NUMBER() OVER (PARTITION BY scope ORDER BY check_ts DESC) = 1
        """)))
        versions = versions_future.result()
        last_checks = {r["scope"]: r for r in checks_future.result()}

    jobs_by_version: dict[str, list] = defaultdict(list)
    if versions:
        params = [bigquery.ArrayQueryParameter("ids", "STRING", [v["version_id"] for v in versions]),
                  bigquery.ArrayQueryParameter("days", "DATE", sorted({v["build_ts"].date() for v in versions}))]
        for r in client.query_and_wait(f"""
            SELECT version_id, job_id, reference, title, org_key, org_name, url_norm, close_date, first_seen_ts,
                   ats_org_id
            FROM `{t('version_jobs')}`
            WHERE version_id IN UNNEST(@ids) AND DATE(build_ts) IN UNNEST(@days)
        """, job_config=bigquery.QueryJobConfig(query_parameters=params)):
            jobs_by_version[r["version_id"]].append(r)

    ranked: dict[str, list] = defaultdict(list)
    for v in sorted(versions, key=lambda r: (r["build_ts"], r["first_seen_ts"]), reverse=True):
        ranked[v["source"]].append(v)

    states: dict[str, SourceState] = {}
    for source in ranked.keys() | (last_checks.keys() - NON_FEED_SCOPES):
        rows = ranked.get(source, [])
        latest = _version(rows[0], jobs_by_version) if rows else None
        previous = _version(rows[1], jobs_by_version) if len(rows) > 1 else None
        states[source] = SourceState(latest=latest, latest_hash=rows[0]["content_hash"] if rows else None,
                                     previous=previous, last_check=_last_check(last_checks.get(source)))
    export = last_checks.get("jobiqo_export")
    return states, (export["jobs"] if export else None), listings_future.result()


def _version(meta, jobs_by_version) -> Version:
    rows = jobs_by_version.get(meta["version_id"], [])
    jobs = tuple(Job(job_id=r["job_id"], reference=r["reference"] or "", title=r["title"] or "",
                     org_key=r["org_key"] or "none:", org_name=r["org_name"] or "",
                     url_norm=r["url_norm"] or "", close_date=r["close_date"],
                     ats_org_id=r["ats_org_id"] or "") for r in rows)
    first = {r["job_id"]: r["first_seen_ts"] for r in rows if r["first_seen_ts"]}
    return Version(meta["source"], meta["version_id"], meta["build_ts"], jobs, first)


def _last_check(row) -> LastCheck | None:
    if row is None:
        return None
    return LastCheck(row["etag"], row["generation"], row["last_modified"], row["build_ts"],
                     row["last_build_date"], row["duplicate_ids"], row["jobs"])


# --------------------------------------------------------------------------- writes

def _jsonable(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _load(client: bigquery.Client, settings: Settings, table: str, rows: list[dict],
          write_disposition: str = "WRITE_APPEND") -> bigquery.LoadJob:
    config = bigquery.LoadJobConfig(schema=SCHEMAS[table], write_disposition=write_disposition,
                                    source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON)
    return client.load_table_from_json([{k: _jsonable(v) for k, v in r.items()} for r in rows],
                                       settings.table(table), job_config=config)


def _wait(*jobs) -> None:
    for job in jobs:
        job.result()


def delete_orphans(client: bigquery.Client, settings: Settings, versions: list[Version]) -> None:
    t = settings.table
    params = [bigquery.ArrayQueryParameter("ids", "STRING", [v.version_id for v in versions]),
              bigquery.ArrayQueryParameter("days", "DATE", sorted({v.build_ts.date() for v in versions}))]
    client.query(f"""
        DELETE FROM `{t('version_jobs')}` WHERE version_id IN UNNEST(@ids) AND DATE(build_ts) IN UNNEST(@days);
        DELETE FROM `{t('employer_checks')}` WHERE version_id IN UNNEST(@ids);
    """, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()


def version_rows(out: RunOutput, states: dict[str, SourceState]) -> tuple[list[dict], list[dict]]:
    """(version_jobs rows, feed_versions rows) for this run's new versions."""
    job_rows, version_meta = [], []
    for source, v in out.new_versions.items():
        prev = states.get(source, SourceState()).latest
        for j in v.jobs:
            job_rows.append({"version_id": v.version_id, "source": source, "build_ts": v.build_ts,
                             "job_id": j.job_id, "reference": j.reference, "org_key": j.org_key,
                             "org_name": j.org_name, "title": j.title, "url_norm": j.url_norm,
                             "close_date": j.close_date, "first_seen_ts": v.first_seen_of(j.job_id),
                             "ats_org_id": j.ats_org_id or None})
        m = out.new_version_meta[source]
        version_meta.append({"version_id": v.version_id, "source": source, "build_ts": v.build_ts,
                             "last_build_date": m["last_build_date"], "first_seen_ts": m["first_seen_ts"],
                             "generation": m["generation"], "content_hash": m["content_hash"],
                             "jobs": len(v.jobs), "employers": len({j.org_key for j in v.jobs}),
                             "prev_version_id": prev.version_id if prev else None})
    return job_rows, version_meta


def write_run(client: bigquery.Client, settings: Settings, out: RunOutput,
              states: dict[str, SourceState], crash_after_version_rows: bool = False) -> None:
    """Write one run in commit order. `crash_after_version_rows` exists only so the integration
    test can simulate a run dying before its markers are written."""
    if out.new_versions:
        delete_orphans(client, settings, list(out.new_versions.values()))
        job_rows, version_meta = version_rows(out, states)
        employer = [e.__dict__ for e in out.employer_rows]
        _wait(*[_load(client, settings, name, rows) for name, rows in
                (("version_jobs", job_rows), ("employer_checks", employer)) if rows])
        if crash_after_version_rows:
            raise RuntimeError("simulated crash before the feed_versions marker")
        _wait(_load(client, settings, "feed_versions", version_meta))
    run_ts = out.checks[0]["check_ts"]
    per_run = {
        "jobiqo_gaps": [{"check_ts": run_ts, "source": g.source, "org_key": g.org_key, "org_name": g.org_name,
                         "job_id": g.job_id, "title": g.title, "first_seen_ts": g.first_seen,
                         "close_date": g.close_date} for g in out.gaps],
        "employer_live": out.employer_live,
        "duplicates": out.duplicates,
        "export_orgs": out.export_orgs,
        "export_listings": out.listings,
    }
    _wait(*[_load(client, settings, name, rows) for name, rows in per_run.items() if rows])
    _wait(_load(client, settings, "checks", out.checks))
