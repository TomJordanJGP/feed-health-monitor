"""Pure display logic for the dashboard: UK times, labels, and the tables. No Streamlit import,
so it can be tested headless (including the pyarrow serialisation st.dataframe uses)."""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

LONDON = ZoneInfo("Europe/London")
DASH = "—"
TOTAL = "Total"

STATUS_LABELS = {"green": "🟢 OK", "orange": "🟠 Ageing", "red": "🔴 Stale", "error": "⚠️ Error", "unknown": "⚪ Unknown"}


def uk_time(ts) -> str:
    """'Tue 29 Sep, 14:16' in UK time (BST or GMT as applicable); a dash when missing."""
    if ts is None or pd.isna(ts):
        return DASH
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize(timezone.utc)
    return ts.tz_convert(LONDON).strftime("%a %d %b, %H:%M")


def age_label(hours) -> str:
    if hours is None or pd.isna(hours):
        return DASH
    if hours < 1:
        return f"{round(hours * 60)} min"
    if hours < 48:
        return f"{hours:.1f} h"
    return f"{hours / 24:.1f} days"


def thresholds_label(orange_hours, red_hours) -> str:
    """'26 h / 32 h': when a row turns orange and red. A dash for a row without thresholds."""
    if any(v is None or pd.isna(v) for v in (orange_hours, red_hours)):
        return DASH
    return f"{orange_hours:g} h / {red_hours:g} h"


def status_label(status) -> str:
    return STATUS_LABELS.get(status, DASH) if isinstance(status, str) else DASH


def monitor_state(last_run: datetime | None, now: datetime, orange_hours: float, red_hours: float) -> str:
    """How fresh the monitor's own data is: a dead monitor must not leave the page looking green."""
    if last_run is None or pd.isna(last_run):
        return "red"
    hours = (pd.Timestamp(now) - pd.Timestamp(last_run)).total_seconds() / 3600
    return "red" if hours > red_hours else "orange" if hours > orange_hours else "green"


def truthy(series: pd.Series) -> pd.Series:
    """True only where the value is True: None/NA count as False, for object or nullable dtypes."""
    return series.eq(True).fillna(False).astype(bool)


def _int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def _count_text(series: pd.Series) -> pd.Series:
    """Counts as display text ('8,624', or a dash where there is nothing to compare). Used for
    small tables: Streamlit renders numeric NA as 'None' whatever the formatting."""
    return _int(series).map(lambda n: DASH if pd.isna(n) else f"{int(n):,}")


def column_total(series: pd.Series):
    """A plain sum; NA only when every value is NA (e.g. nothing to compare on a first check)."""
    return _int(series).sum(min_count=1)


def _with_total(table: pd.DataFrame, first_col: str, sums: dict[str, pd.Series]) -> pd.DataFrame:
    """Append a Total row that simply sums the given (numeric) source columns."""
    total = dict.fromkeys(table.columns, "")
    total[first_col] = TOTAL
    for col, series in sums.items():
        total[col] = _count_text(pd.Series([column_total(series)])).iloc[0]
    return pd.DataFrame([*table.to_dict("records"), total], columns=table.columns)


# --------------------------------------------------------------------------- feed status

def _status_rows(rows: pd.DataFrame) -> pd.DataFrame:
    def note(r) -> str:
        parts = [r["error"]] if isinstance(r["error"], str) else []
        if isinstance(r.get("note"), str):
            parts.append(r["note"])
        if r["scope"].endswith(".xml") and not bool(r["imported"]):
            parts.append("not imported by Jobiqo")
        if r["scope"].endswith(".xml") and not bool(r["configured"]):
            parts.append("not in config/feeds.yml")
        if r["scope"] == "jobiqo_export" and isinstance(r.get("export_status"), str) and r["export_status"] != "ok":
            parts.append(r["export_status"])
        return "; ".join(parts)

    return pd.DataFrame({
        "Feed": rows["label"],
        "Status": rows["status"].map(status_label),
        "Last built": rows["build_ts"].map(uk_time),
        "Age": rows["age_hours"].map(age_label),
        "Orange / red after": [thresholds_label(o, r) for o, r in zip(rows["orange_hours"], rows["red_hours"])],
        "Jobs": _count_text(rows["jobs"]),
        "Employers": _count_text(rows["employers"]),
        "Notes": rows.apply(note, axis=1) if len(rows) else pd.Series(dtype="object"),
    })


def incoming_table(status: pd.DataFrame) -> pd.DataFrame:
    """The shown feeds on the feed map, stalest first. A feed Jobiqo doesn't import (Tribepad)
    is listed with a note but left out of the Total, which counts what Jobiqo takes in."""
    rows = status[status["scope"].str.endswith(".xml") & truthy(status["show"])]
    rows = rows.sort_values("age_hours", ascending=False, na_position="first")
    imported = rows[truthy(rows["imported"])]
    return _with_total(_status_rows(rows), "Feed", {"Jobs": imported["jobs"], "Employers": imported["employers"]})


def outgoing_table(status: pd.DataFrame) -> pd.DataFrame:
    """What Jobiqo publishes: its Appcast export (employers = distinct Jobiqo organisations)."""
    rows = status[status["scope"] == "jobiqo_export"].copy()
    rows["label"] = "Jobiqo export (what's live on the board)"
    return _with_total(_status_rows(rows), "Feed", {"Jobs": rows["jobs"], "Employers": rows["employers"]})


# --------------------------------------------------------------------------- summary

_SUMMARY_COUNTS = {
    "Employers": "employers_total", "Employers added": "employers_added", "Employers removed": "employers_removed",
    "Vacancies": "vacancies_total", "Vacancies added": "vacancies_added", "Vacancies removed": "vacancies_removed",
    "Live on Jobiqo": "live", "Not reaching Jobiqo": "not_reaching",
}


def summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per feed plus a Total row that is a plain sum of each column (a vacancy or
    employer carried by two feeds counts in both, as it does in each feed's own row)."""
    rows = summary[summary["scope"] != "ALL"].sort_values("label")
    table = pd.DataFrame({"Feed": rows["label"], **{col: _count_text(rows[src]) for col, src in _SUMMARY_COUNTS.items()}})
    # A feed's first version has nothing before it to compare with.
    table["Changes since"] = [("first check" if pd.isna(ts) else uk_time(ts)) for ts in rows["prev_version_ts"]]
    return _with_total(table, "Feed", {col: rows[src] for col, src in _SUMMARY_COUNTS.items()})


def summary_totals(summary: pd.DataFrame) -> dict:
    """The pull-out numbers: plain per-feed totals, plus the all-feeds duplicate count."""
    rows = summary[summary["scope"] != "ALL"]
    all_row = summary[summary["scope"] == "ALL"]
    totals = {key: column_total(rows[src]) for key, src in (
        ("employers", "employers_total"), ("vacancies", "vacancies_total"),
        ("live", "live"), ("not_reaching", "not_reaching"))}
    totals["duplicates"] = column_total(all_row["duplicates"]) if not all_row.empty else pd.NA
    return totals


# --------------------------------------------------------------------------- new vacancies

NOT_FROM_A_FEED = ("Made on Jobiqo", "Not in a monitored feed")


def _new_vacancies_days(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows["day"] = pd.to_datetime(rows["day"].astype(str)).dt.normalize()
    rows["new_vacancies"] = pd.to_numeric(rows["new_vacancies"]).astype(int)
    return rows


def new_vacancy_groups(rows: pd.DataFrame) -> list[str]:
    """Column and stack order: feeds with the most new vacancies first, then the non-feed groups."""
    totals = rows.groupby("feed")["new_vacancies"].sum()
    feeds = sorted((f for f in totals.index if f not in NOT_FROM_A_FEED), key=lambda f: (-totals[f], f))
    return feeds + [f for f in NOT_FROM_A_FEED if f in totals.index]


def new_vacancies_chart_data(rows: pd.DataFrame) -> pd.DataFrame:
    """v_new_vacancies rows with the day as a date and each group's stack position."""
    rows = _new_vacancies_days(rows)
    position = {g: i for i, g in enumerate(new_vacancy_groups(rows))}
    return rows.assign(stack=rows["feed"].map(position))


def new_vacancies_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per day, newest first, every day from the first to the last (0 when nothing was
    published); a column per feed and a Total. Counts stay numeric so the table sorts."""
    if rows.empty:
        return pd.DataFrame(columns=["Day", "Total"])
    rows = _new_vacancies_days(rows)
    groups = new_vacancy_groups(rows)
    days = pd.date_range(rows["day"].min(), rows["day"].max(), freq="D")
    wide = (rows.pivot_table(index="day", columns="feed", values="new_vacancies", aggfunc="sum", fill_value=0)
            .reindex(index=days, columns=groups, fill_value=0).astype(int))
    wide["Total"] = wide.sum(axis=1)
    wide = wide.iloc[::-1]
    table = wide.reset_index(drop=True)
    table.insert(0, "Day", [d.strftime("%a %d %b") for d in wide.index])
    table.columns.name = None
    return table


# --------------------------------------------------------------------------- employers

def issue_mask(rows: pd.DataFrame) -> pd.Series:
    """An employer needs a look if it stopped showing, lost jobs before their closing dates, or
    has jobs that aren't reaching Jobiqo. Removals with no closing date are shown but not
    flagged: Backfill V1 has no closing dates at all, so they happen every day. Nor are jobs in
    a feed Jobiqo doesn't import (not_imported): those are expected to be missing. Counts are NA
    on a feed's first version (nothing to compare), which is not an issue."""
    return (~truthy(rows["still_showing"])
            | rows["removed_unexpected"].fillna(0).gt(0)
            | rows["not_reaching"].fillna(0).gt(0)).astype(bool)


def registry_names(employers: pd.DataFrame, clients: pd.DataFrame | None) -> pd.Series:
    """Each employer row's client name in the registry, by Jobiqo ID (an org key's number); NA
    where the registry has no such client, or no clients were read."""
    if clients is None or clients.empty:
        return pd.Series(pd.NA, index=employers.index, dtype="object")
    by_id = dict(zip(_id_text(clients["jobiqo_org_id"]), clients["jobiqo_org_name"]))
    return _employer_jobiqo_id(employers["org_key"]).map(by_id)


def employers_table(employers: pd.DataFrame, feeds: list[str] | None = None, search: str = "",
                    issues_only: bool = False, clients: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per employer per feed, named as the client registry names it; the feed's own name
    (an old name, say, as Tribepad still uses for a merged council) shows beside it when it
    differs. The search matches either name."""
    rows = employers[truthy(employers["show"])].copy()
    rows["_name"] = registry_names(rows, clients).fillna(rows["org_name"])
    feed_name = rows["org_name"].fillna("")
    rows["_feed_name"] = feed_name.where(feed_name.str.strip().str.casefold()
                                         != rows["_name"].fillna("").str.strip().str.casefold(), "")
    for col in ("jobs_prev", "jobs_now", "on_jobiqo", "expired", "removed_unexpected", "removed_no_close", "moved",
                "not_reaching", "not_imported"):
        rows[col] = _int(rows[col])
    if feeds:
        rows = rows[rows["label"].isin(feeds)]
    if search:
        rows = rows[(rows["_name"].fillna("") + " " + rows["_feed_name"]).str.contains(
            search.strip(), case=False, regex=False)]
    rows["still_showing"] = truthy(rows["still_showing"])
    rows["_issue"] = issue_mask(rows)
    if issues_only:
        rows = rows[rows["_issue"]]
    rows = rows.sort_values(
        ["_issue", "still_showing", "removed_unexpected", "not_reaching", "jobs_now"],
        ascending=[False, True, False, False, False], na_position="last")

    def showing(r) -> str:
        return "✅ Yes" if bool(r["still_showing"]) else f"❌ No (last seen {uk_time(r['last_seen_ts'])})"

    return pd.DataFrame({
        "Employer": rows["_name"],
        "Name in feed": rows["_feed_name"],
        "Feed": rows["label"],
        "Showing": rows.apply(showing, axis=1) if len(rows) else pd.Series(dtype="object"),
        "Jobs last check": rows["jobs_prev"],
        "Jobs this check": rows["jobs_now"],
        "On Jobiqo": rows["on_jobiqo"],
        "Expired (expected)": rows["expired"],
        "Removed (unexpected)": rows["removed_unexpected"],
        "Removed (no closing date)": rows["removed_no_close"],
        "Moved to another feed": rows["moved"],
        "Not reaching Jobiqo": rows["not_reaching"],
        "Not imported": rows["not_imported"],
        "This check": rows["this_check_ts"].map(uk_time),
        "Last check": rows.apply(lambda r: uk_time(r["last_check_ts"]) if not pd.isna(r["last_check_ts"])
                                 else ("first check" if r["still_showing"] else DASH), axis=1)
                      if len(rows) else pd.Series(dtype="object"),
    })


# --------------------------------------------------------------------------- duplicates

def duplicates_table(dups: pd.DataFrame, feeds: list[str] | None = None, search: str = "") -> pd.DataFrame:
    """One row per vacancy listed in two or more feeds, with how the copies were matched and how
    many of them are live on Jobiqo (each live copy is a separate advert on the board)."""
    columns = ["Employer", "Vacancy", "Feeds", "Matched on", "Copies live on Jobiqo"]
    if dups.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for _, g in dups.groupby("group_id", sort=False):
        labels = sorted(g["label"].fillna(g["source"]))
        if feeds and not set(labels) & set(feeds):
            continue
        employer = " / ".join(sorted(set(g["org_name"].dropna()))) or DASH
        title = g["title"].dropna().iloc[0] if g["title"].notna().any() else DASH
        if search and search.casefold() not in f"{employer} {title}".casefold():
            continue
        live = g["live"]
        copies = "unknown" if live.isna().any() else f"{int(truthy(live).sum())} of {len(g)}"
        rows.append({"Employer": employer, "Vacancy": title, "Feeds": " + ".join(labels),
                     "Matched on": g["basis"].iloc[0], "Copies live on Jobiqo": copies})
    return pd.DataFrame(rows, columns=columns).sort_values(["Employer", "Vacancy"], ignore_index=True)


def live_twice(dups: pd.DataFrame) -> int | None:
    """Duplicated vacancies with 2+ copies live on Jobiqo, i.e. advertised more than once."""
    if dups.empty or dups["live"].isna().any():
        return None
    return int((dups.groupby("group_id")["live"].apply(lambda s: truthy(s).sum()) >= 2).sum())


# --------------------------------------------------------------------------- clients

# The client registry's statuses (set by people there), in the order the filter lists them.
CLIENT_STATUS_LABELS = {"active": "Active", "new": "New", "dormant": "Dormant", "dissolved_posting": "Dissolved, still posting",
                        "merged": "Merged", "dissolved": "Dissolved"}
JOBS_LABELS = {"in_feeds": "In a feed", "jobiqo_only": "Only on Jobiqo", "last_seen": "Not now",
               "never_seen": "None seen"}
HAS_JOBS = ("in_feeds", "jobiqo_only")
# Statuses that say a client isn't posting any more: jobs from one mean the status is out of date.
NOT_POSTING = ("dormant", "merged", "dissolved")
NOT_ACTIVE_WITH_JOBS = "Not active, has jobs"
ACTIVE_NO_JOBS = "Active, no jobs"
CHECK_ORDER = (NOT_ACTIVE_WITH_JOBS, ACTIVE_NO_JOBS)
FEED_ID_PROBLEMS = {"not_in_registry": "Not in the registry", "pending": "Pending in the registry (no Jobiqo ID)",
                    "maps_elsewhere": "Registry maps it to another client"}


def client_status_label(status) -> str:
    return CLIENT_STATUS_LABELS.get(status, status) if isinstance(status, str) and status else DASH


def client_status_options(clients: pd.DataFrame) -> list[str]:
    """The statuses present, in the registry's order; any status this code doesn't know comes last."""
    order = list(CLIENT_STATUS_LABELS.values())
    present = set(clients["status"].map(client_status_label)) if not clients.empty else set()
    return sorted(present, key=lambda s: (order.index(s) if s in order else len(order), s))


def client_check(row) -> str:
    """Whether a client's jobs contradict its registry status: an active client with nothing in a
    feed or on Jobiqo (is a feed or the mapping broken?), or a client marked as no longer posting
    that has jobs (is the status out of date?). "" when they agree."""
    has_jobs = row["jobs_status"] in HAS_JOBS
    if row["status"] == "active" and not has_jobs:
        return ACTIVE_NO_JOBS
    if row["status"] in NOT_POSTING and has_jobs:
        return NOT_ACTIVE_WITH_JOBS
    return ""


def _jobs_text(row) -> str:
    if row["jobs_status"] == "last_seen":
        return f"Not now (last in a feed {uk_time(row['last_in_feed_ts']).split(',')[0]})"
    return JOBS_LABELS.get(row["jobs_status"], DASH)


def _id_text(series: pd.Series) -> pd.Series:
    return series.map(lambda v: "" if v is None or pd.isna(v) else str(int(v)))


def clients_table(clients: pd.DataFrame, statuses: list[str] | None = None, jobs: list[str] | None = None,
                  search: str = "", check_only: bool = False) -> pd.DataFrame:
    """One row per registry client; filters take the display labels. Clients to check come first:
    not active but with jobs, then active with no jobs, the one most recently in a feed first
    (most likely a new break); then the rest, most jobs first."""
    columns = ["Client", "Jobiqo ID", "Status", "Status since", "To check", "Jobs", "Feed jobs", "On Jobiqo",
               "Feeds", "Name in feeds", "Output feed", "Capture methods", "Client IDs"]
    if clients.empty:
        return pd.DataFrame(columns=columns)
    rows = clients.copy()
    rows["_status"] = rows["status"].map(client_status_label)
    rows["_jobs"] = rows["jobs_status"].map(JOBS_LABELS).fillna(DASH)
    rows["_check"] = rows.apply(client_check, axis=1)
    rows["_id"] = _id_text(rows["jobiqo_org_id"])
    if statuses:
        rows = rows[rows["_status"].isin(statuses)]
    if jobs:
        rows = rows[rows["_jobs"].isin(jobs)]
    if search:
        needle = search.strip().casefold()
        haystack = (rows["jobiqo_org_name"].fillna("") + " " + rows["_id"] + " " + rows["feed_names"].fillna("")
                    + " " + rows["client_ids"].fillna(""))
        rows = rows[haystack.str.casefold().str.contains(needle, regex=False)]
    if check_only:
        rows = rows[rows["_check"] != ""]
    rank = {check: i for i, check in enumerate(CHECK_ORDER)}
    rows["_rank"] = rows["_check"].map(lambda c: rank.get(c, len(rank)))
    rows["_feed"] = _int(rows["feed_jobs"])
    rows["_jobiqo"] = _int(rows["jobiqo_jobs"])
    rows["_last"] = pd.to_datetime(rows["last_in_feed_ts"], utc=True)
    rows = rows.sort_values(["_rank", "_feed", "_jobiqo", "_last", "jobiqo_org_name"],
                            ascending=[True, False, False, False, True], na_position="last")
    feed_names = rows["feed_names"].fillna("")
    return pd.DataFrame({
        "Client": rows["jobiqo_org_name"],
        "Jobiqo ID": rows["_id"],
        "Status": rows["_status"],
        "Status since": rows["status_since"].map(lambda t: uk_time(t).split(",")[0]),
        "To check": rows["_check"],
        "Jobs": rows.apply(_jobs_text, axis=1) if len(rows) else pd.Series(dtype="object"),
        "Feed jobs": rows["_feed"],
        "On Jobiqo": rows["_jobiqo"],
        "Feeds": rows["feeds"].fillna(""),
        "Name in feeds": feed_names.where(feed_names != rows["jobiqo_org_name"], ""),
        "Output feed": rows["output_feed"].fillna(""),
        "Capture methods": rows["capture_methods"].fillna(""),
        "Client IDs": rows["client_ids"].fillna(""),
    }, columns=columns).reset_index(drop=True)


def _employer_jobiqo_id(org_key: pd.Series) -> pd.Series:
    """An org key's number ("jgp:934" -> "934"); "" for a job with no organisation ("none:")."""
    return org_key.fillna("").str.partition(":")[2]


def employers_not_in_registry(employers: pd.DataFrame, clients: pd.DataFrame, search: str = "") -> pd.DataFrame:
    """Employers with jobs in a shown feed now whose Jobiqo ID is no registry client's (jobs with no
    organisation at all included): one row per employer, its feeds combined, most jobs first."""
    columns = ["Employer", "Jobiqo ID", "Feeds", "Jobs now", "On Jobiqo"]
    known = set(_id_text(clients["jobiqo_org_id"])) if not clients.empty else set()
    ids = _employer_jobiqo_id(employers["org_key"])
    rows = employers[truthy(employers["show"]) & _int(employers["jobs_now"]).fillna(0).gt(0) & ~ids.isin(known)]
    if search:
        rows = rows[rows["org_name"].str.contains(search.strip(), case=False, na=False, regex=False)]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    grouped = rows.assign(jobs_now=_int(rows["jobs_now"]), on_jobiqo=_int(rows["on_jobiqo"])).groupby(
        "org_key", sort=False).agg(org_name=("org_name", "first"), feeds=("label", lambda s: ", ".join(sorted(set(s)))),
                                   jobs_now=("jobs_now", "sum"), on_jobiqo=("on_jobiqo", lambda s: s.sum(min_count=1)))
    grouped = grouped.reset_index().sort_values(["jobs_now", "org_name"], ascending=[False, True])
    jobiqo_id = _employer_jobiqo_id(grouped["org_key"])
    return pd.DataFrame({
        "Employer": grouped["org_name"].where(jobiqo_id != "", "(no organisation)"),
        "Jobiqo ID": jobiqo_id.replace("", DASH),
        "Feeds": grouped["feeds"],
        "Jobs now": _int(grouped["jobs_now"]),
        "On Jobiqo": _int(grouped["on_jobiqo"]),
    }, columns=columns).reset_index(drop=True)


def feed_ids_table(feed_ids: pd.DataFrame, search: str = "") -> pd.DataFrame:
    """Feed ATS accounts the registry doesn't know, has pending, or maps to another client."""
    columns = ["Feed", "ATS account", "Employer in the feed", "Jobs", "Problem", "Registry says"]
    rows = feed_ids
    if search and not rows.empty:
        haystack = rows["org_name"].fillna("") + " " + rows["ats_org_id"].fillna("") + " " + \
            rows["registry_jobiqo_org_name"].fillna("")
        rows = rows[haystack.str.casefold().str.contains(search.strip().casefold(), regex=False)]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    rows = rows.sort_values(["problem", "jobs"], ascending=[True, False])
    said = rows["registry_jobiqo_org_name"].fillna("") + " (" + _id_text(rows["registry_jobiqo_org_id"]) + ")"
    return pd.DataFrame({
        "Feed": rows["label"],
        "ATS account": rows["ats_org_id"],
        "Employer in the feed": rows["org_name"].fillna("") + " (" + _employer_jobiqo_id(rows["org_key"]) + ")",
        "Jobs": _int(rows["jobs"]),
        "Problem": rows["problem"].map(FEED_ID_PROBLEMS).fillna(rows["problem"]),
        "Registry says": said.where(rows["registry_jobiqo_org_id"].notna(), ""),
    }, columns=columns).reset_index(drop=True)


def clients_totals(clients: pd.DataFrame, employers: pd.DataFrame, feed_ids: pd.DataFrame) -> dict:
    """The pull-out numbers for the Clients tab."""
    checks = clients.apply(client_check, axis=1) if not clients.empty else pd.Series(dtype="object")
    return {
        "active": int(clients["status"].eq("active").sum()) if not clients.empty else 0,
        "active_no_jobs": int(checks.eq(ACTIVE_NO_JOBS).sum()),
        "not_active_with_jobs": int(checks.eq(NOT_ACTIVE_WITH_JOBS).sum()),
        "employers_not_in_registry": len(employers_not_in_registry(employers, clients)),
        "feed_ids": len(feed_ids),
    }
