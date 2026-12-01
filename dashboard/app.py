"""Feed health dashboard.

  venv/bin/streamlit run dashboard/app.py --server.port 8503

Reads the feed_health views (production by default; FEED_HEALTH_DASHBOARD_DATASET=feed_health_dev
for the local dataset). Credentials: st.secrets["gcp_service_account"] when hosted, otherwise
the collector key named in .env. Staff only: dashboard/access.py signs viewers in with Google
and checks the staff group before anything is read.
"""
from __future__ import annotations

import importlib
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from google.auth.transport.requests import AuthorizedSession
from google.cloud import bigquery
from google.oauth2.service_account import Credentials

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, for feed_health/dashboard

from dashboard import access, api_usage, helpers, vertex  # noqa: E402
from feed_health.config import load_settings  # noqa: E402

# Streamlit re-runs this file on every interaction but keeps imported modules in memory. After a
# push, Streamlit Cloud ran the new app.py against the old api_usage ("no attribute
# 'period_options'", 2026-12-01). Reloading the pure display modules (helpers first: api_usage
# imports from it) keeps them in step with this file; they're small, so it costs milliseconds.
helpers = importlib.reload(helpers)
api_usage = importlib.reload(api_usage)
vertex = importlib.reload(vertex)

LOGO = "https://media.jobsgopublic.com/wp-content/uploads/2025/10/JGP-Logo_RGB.png"
SCOPES = ["https://www.googleapis.com/auth/bigquery"]
MONITORING_SCOPES = ["https://www.googleapis.com/auth/monitoring.read"]  # Vertex AI tab

st.set_page_config(page_title="Feed health · Jobs Go Public", page_icon="🩺", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'DM Sans', sans-serif; font-weight: 700; color: #643791; }
</style>
""", unsafe_allow_html=True)
st.logo(LOGO, size="large")
access.require_staff()

settings = load_settings(require_urls=False)
DATASET = os.environ.get("FEED_HEALTH_DASHBOARD_DATASET", "feed_health")
# Both Cloud Billing exports in one shape, in GBP (the view's SQL is kept out of this public repo)
BILLING_VIEW = f"{settings.bq_project}.billing_data.v_api_usage"
PRICES_VIEW = f"{settings.bq_project}.billing_data.v_sku_prices"  # Google's latest price list


def credentials(scopes: list[str]) -> Credentials:
    try:
        info = st.secrets["gcp_service_account"]
        return Credentials.from_service_account_info(dict(info), scopes=scopes)
    except (KeyError, FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return Credentials.from_service_account_file(str(settings.credentials_path), scopes=scopes)


@st.cache_resource
def client() -> bigquery.Client:
    return bigquery.Client(project=settings.bq_project, credentials=credentials(SCOPES), location=settings.bq_location)


@st.cache_resource
def monitoring() -> AuthorizedSession:
    """Cloud Monitoring, read-only: the service account has Monitoring Viewer on the Vertex projects."""
    return AuthorizedSession(credentials(MONITORING_SCOPES))


def show_table(table: pd.DataFrame, **kwargs) -> None:
    """Numbers stay numeric (sortable); missing values display as a dash rather than 'None'."""
    st.dataframe(table.style.format(na_rep=helpers.DASH), hide_index=True, width="stretch", **kwargs)


@st.cache_data(ttl=300, show_spinner=False)
def view(name: str) -> pd.DataFrame:
    sql = f"SELECT * FROM `{settings.bq_project}.{DATASET}.{name}`"
    return client().query_and_wait(sql).to_dataframe(create_bqstorage_client=False)


@st.cache_data(ttl=3600, show_spinner=False)
def api_usage_rows() -> pd.DataFrame:
    """Every day of billing data (a few thousand rows); the tab filters in memory. Billing data
    only moves every few hours, so an hour's cache is plenty."""
    sql = f"SELECT * FROM `{BILLING_VIEW}`"
    return client().query_and_wait(sql).to_dataframe(create_bqstorage_client=False)


@st.cache_data(ttl=3600, show_spinner=False)
def sku_price_rows() -> pd.DataFrame:
    """Price tiers for the SKUs we've used (the full list holds ~100k SKUs)."""
    sql = (f"SELECT * FROM `{PRICES_VIEW}` "
           f"WHERE sku_id IN (SELECT DISTINCT sku_id FROM `{BILLING_VIEW}`)")
    return client().query_and_wait(sql).to_dataframe(create_bqstorage_client=False)


@st.cache_data(ttl=900, show_spinner=False)
def vertex_series(metric: str) -> dict[str, list[dict]]:
    """One Cloud Monitoring metric for every Vertex project: each minute with calls, all history
    (a few hundred points), filtered in memory. 15 minutes' cache, so today's calls show up well
    before the billing export has them."""
    now = datetime.now(timezone.utc)
    return {project: vertex.fetch_series(monitoring(), project, metric, now) for project in vertex.PROJECTS}


def api_key_names() -> dict:
    """Optional friendly names for API keys, by their last 4 characters: the app's secrets
    [api_usage_names], e.g. Ab12 = "Website location search". Never in this public repo."""
    try:
        return {str(k): str(v) for k, v in st.secrets.get("api_usage_names", {}).items()}
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return {}


# --------------------------------------------------------------------------- header

st.title("Feed health")
st.caption("Is each feed being rebuilt, and are any employers' jobs disappearing or not reaching Jobiqo?")

with st.spinner("Loading the latest checks…"):
    status, summary, employers = view("v_feed_status"), view("v_summary"), view("v_employers")
    duplicates, companies = view("v_duplicates"), view("v_companies")
    new_vacancies = view("v_new_vacancies")

if status.empty:
    st.info(f"No checks recorded in `{DATASET}` yet. The collector runs hourly at :47.")
    st.stop()

last_run = status["check_ts"].max()
now = datetime.now(timezone.utc)
mon = settings.monitor
monitor = helpers.monitor_state(last_run, now, mon.monitor_orange_hours, mon.monitor_red_hours)
minutes = int((pd.Timestamp(now) - pd.Timestamp(last_run)).total_seconds() // 60)
head_left, head_right = st.columns([4, 1])
head_left.markdown(f"**Last check:** {helpers.uk_time(last_run)} ({helpers.age_label(minutes / 60)} ago) "
                   f"{helpers.STATUS_LABELS[monitor].split()[0]}")
if head_right.button("Refresh", width="stretch"):
    st.cache_data.clear()
    st.rerun()
if monitor != "green":
    (st.error if monitor == "red" else st.warning)(
        f"The monitor hasn't recorded a check for {helpers.age_label(minutes / 60)}. The figures below may be "
        "out of date: check the collector's GitHub Action (TomJordanJGP/feed-health-monitor).")

tab_status, tab_summary, tab_new, tab_employers, tab_dups, tab_companies, tab_api, tab_vertex = st.tabs(
    ["Feed status", "Summary", "New vacancies", "Employers", "Duplicates", "Companies", "API usage", "Vertex AI"])


def number(value) -> str:
    return "unavailable" if value is None or pd.isna(value) else f"{int(value):,}"


# --------------------------------------------------------------------------- feed status

with tab_status:
    incoming = helpers.incoming_table(status)
    counts = incoming["Status"].value_counts()
    st.subheader("Incoming feeds")
    st.markdown(" · ".join(f"{label} **{counts.get(label, 0)}**" for label in
                           (helpers.STATUS_LABELS[s] for s in ("green", "orange", "red", "error"))
                           if counts.get(label, 0)))
    show_table(incoming)
    st.caption(f"The feeds on the feed map. Age is the time between when the feed's XML was last rebuilt and "
               f"the check. The colour follows each feed's rebuild schedule (Orange / red after; set per feed in "
               f"config/feeds.yml): most feeds are rebuilt once a day in the morning, so they turn orange after "
               f"{settings.default_orange_hours:g} h (today's build is late) and red after "
               f"{settings.default_red_hours:g} h (the day's build was missed); feeds rebuilt every 2 h turn "
               f"orange after one missed build. Jobiqo imports every ~3 h, but can only pick up changes once the "
               f"XML has been rebuilt. A feed Jobiqo doesn't import (Tribepad) is listed but left out of the Total.")
    st.subheader("Outgoing feed")
    show_table(helpers.outgoing_table(status))
    st.caption("What Jobiqo publishes: every live job on the board, including jobs created directly on the "
               "site. Employers are distinct Jobiqo organisations.")

# --------------------------------------------------------------------------- summary

with tab_summary:
    totals = helpers.summary_totals(summary)
    twice = helpers.live_twice(duplicates)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Employers", number(totals["employers"]))
    c2.metric("Vacancies in feeds", number(totals["vacancies"]))
    live = totals["live"]
    share = None if pd.isna(live) or not totals["vacancies"] else f"{live / totals['vacancies']:.0%} of listings"
    c3.metric("Live on Jobiqo", number(live), share, delta_color="off", delta_arrow="off")
    c4.metric("Duplicate vacancies", number(totals["duplicates"]),
              None if twice is None else f"{twice:,} live twice", delta_color="off", delta_arrow="off")
    c5.metric("Not reaching Jobiqo", number(totals["not_reaching"]))
    show_table(helpers.summary_table(summary))
    st.caption("Totals are plain sums of each column, so a vacancy or employer carried by two feeds counts in "
               "both (see Duplicates). Added and removed compare each feed's latest version with its previous "
               "one (\"Changes since\"). **Live on Jobiqo:** listings from the feed that are published on "
               f"Jobiqo. **Not reaching Jobiqo:** listings in a feed for {mon.not_reaching_grace_hours:g} h+ "
               "that aren't past their closing date and aren't live in any form. Feeds Jobiqo doesn't import "
               "(Tribepad) aren't counted here; see **Not imported** on the Employers tab.")

# --------------------------------------------------------------------------- new vacancies

with tab_new:
    st.subheader("New vacancies per day")
    if new_vacancies.empty:
        st.info("No new vacancies recorded yet.")
    else:
        groups = helpers.new_vacancy_groups(new_vacancies)
        chart = alt.Chart(helpers.new_vacancies_chart_data(new_vacancies)).mark_bar().encode(
            x=alt.X("yearmonthdate(day):T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0)),
            y=alt.Y("sum(new_vacancies):Q", title="New vacancies"),
            color=alt.Color("feed:N", sort=groups, scale=alt.Scale(domain=groups),
                            legend=alt.Legend(title=None, orient="bottom", columns=3, labelLimit=320)),
            order=alt.Order("stack:Q"),
            tooltip=[alt.Tooltip("yearmonthdate(day):T", title="Day", format="%a %d %b"),
                     alt.Tooltip("feed:N", title="Feed"),
                     alt.Tooltip("new_vacancies:Q", title="New vacancies", format=",")],
        ).properties(height=380)
        st.altair_chart(chart, width="stretch")
        table = helpers.new_vacancies_table(new_vacancies)
        show_table(table, height=min(38 * (len(table) + 1), 700))
    st.caption("Vacancies first published on Jobiqo each day (UK time), by the feed they came from. Each vacancy "
               "counts once: a job that moves to another feed, or drops out and comes back, isn't new again, and "
               "copies of one vacancy in two feeds (see Duplicates) count once, for the copy published first. "
               "**Made on Jobiqo:** created on the site, not from a feed. Today's figures are so far. History "
               "starts on 30 Sep, the first full day of feed checks.")

# --------------------------------------------------------------------------- employers

with tab_employers:
    feed_labels = sorted(employers.loc[helpers.truthy(employers["show"]), "label"].dropna().unique())
    f1, f2, f3 = st.columns([3, 3, 1.4])
    chosen = f1.multiselect("Feeds", feed_labels, placeholder="All feeds")
    search = f2.text_input("Employer", placeholder="Search by name")
    issues_only = f3.toggle("Issues only", value=True)
    table = helpers.employers_table(employers, chosen, search, issues_only)
    if table.empty and issues_only:
        st.success("No employer issues in the latest checks. Switch off **Issues only** to see every employer.")
    else:
        show_table(table, height=min(38 * (len(table) + 1), 700))
    st.caption("**On Jobiqo:** that employer's listings in that feed which are published on Jobiqo, next to how "
               "many the feed lists (Jobs this check). **None** means there is nothing to compare yet (the "
               "feed has only one version so far), or the column doesn't apply to that feed. **Issues:** an "
               "employer no longer showing, jobs removed before their closing date, or jobs not reaching Jobiqo. "
               "**Expired (expected):** gone within a day of their closing date. **Removed (no closing date):** "
               "can't be judged either way; Backfill V1 carries no closing dates. **Moved:** the same vacancy is "
               "still live in another imported feed. **Not imported:** jobs in a feed Jobiqo doesn't import "
               "(Tribepad) that aren't on Jobiqo in any form, e.g. through the Scraping feed. Expected, so not "
               "an issue.")

# --------------------------------------------------------------------------- duplicates

with tab_dups:
    dup_labels = sorted(duplicates["label"].dropna().unique()) if not duplicates.empty else []
    d1, d2 = st.columns([3, 3])
    dup_feeds = d1.multiselect("Feeds", dup_labels, placeholder="All feeds", key="dup_feeds")
    dup_search = d2.text_input("Employer or vacancy", placeholder="Search", key="dup_search")
    table = helpers.duplicates_table(duplicates, dup_feeds, dup_search)
    groups = duplicates["group_id"].nunique() if not duplicates.empty else 0
    if groups == 0:
        st.success("No vacancy is listed in more than one feed.")
    else:
        st.markdown(f"**{groups:,}** vacancies are listed in two feeds"
                    + (f"; **{twice:,}** of them are live on Jobiqo twice." if twice is not None else "."))
        show_table(table, height=min(38 * (len(table) + 1), 700))
    st.caption("The same vacancy under different IDs in two feeds, matched on the same advert URL or the same "
               "employer and reference. Jobiqo imports each copy, so every live copy is a separate advert.")

# --------------------------------------------------------------------------- companies

with tab_companies:
    hubspot = status[status["scope"] == "hubspot"]
    synced = hubspot["build_ts"].iloc[0] if not hubspot.empty else None
    if synced is None or pd.isna(synced):
        st.info("HubSpot companies haven't been synced yet: the first collector run after 06:00 UTC does it.")
    elif isinstance(hubspot["error"].iloc[0], str) and hubspot["error"].iloc[0]:
        st.warning(f"The latest HubSpot sync failed ({hubspot['error'].iloc[0]}). These are the companies as of "
                   f"{helpers.uk_time(synced)}.")
    elif hubspot["status"].iloc[0] in ("orange", "red"):
        st.warning(f"HubSpot companies were last synced {helpers.uk_time(synced)}, over a day ago.")

    if not companies.empty:
        totals = helpers.companies_totals(companies, employers)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("HubSpot companies", number(totals["companies"]), f"synced {helpers.uk_time(synced)}",
                  delta_color="off", delta_arrow="off")
        k2.metric("Customers with no jobs", number(totals["customers_no_jobs"]),
                  f"of {totals['customers']:,} customers", delta_color="off", delta_arrow="off")
        k3.metric("To clean up in HubSpot", number(totals["cleanup"]))
        k4.metric("Feed employers not in HubSpot", number(totals["employers_not_in_hubspot"]))

        c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 3, 1.4])
        stages = c1.multiselect("Stage", helpers.stage_options(companies), placeholder="All stages")
        matches = c2.multiselect("Match", list(helpers.MATCH_LABELS.values()), placeholder="Any match")
        jobs = c3.multiselect("Jobs", list(helpers.JOBS_LABELS.values()), placeholder="Any jobs")
        company_search = c4.text_input("Company", placeholder="Name, HubSpot ID, Jobiqo ID or ATS ID")
        cleanup_only = c5.toggle("To do only", value=True)
        table = helpers.companies_table(companies, stages, matches, jobs, company_search, cleanup_only)
        if table.empty:
            st.success("Nothing to do with these filters." if cleanup_only else "No company matches these filters.")
        else:
            st.markdown(f"**{len(table):,}** companies")
            show_table(table, height=min(38 * (len(table) + 1), 700))
        st.caption("Every HubSpot company, synced daily, matched to every employer seen in a feed since 29 Sep by "
                   "Jobiqo ID (the feeds' organisation ID), ATS ID (their old account ID) and name. **To do:** "
                   "*Keys disagree*: those keys point to different feed employers (Notes say which). *Duplicate*: "
                   "another company has the same name or ID (Same key as). *Add / Check Jobiqo ID*: it matches a "
                   "feed employer by name only, so its Jobiqo ID is empty or not one any feed uses. *Customer with "
                   "no jobs*: nothing in a feed or on Jobiqo now. **Feed jobs:** in the feeds now. **On Jobiqo:** "
                   "live on the board for its Jobiqo organisation, including jobs posted there directly.")

        st.subheader("Feed employers not in HubSpot")
        missing = helpers.employers_not_in_hubspot(employers, companies, company_search)
        if missing.empty:
            st.success("Every employer with jobs in a feed matches a HubSpot company.")
        else:
            show_table(missing, height=min(38 * (len(missing) + 1), 500))
        st.caption("Employers with jobs in a feed now that no HubSpot company matches by Jobiqo ID, ATS ID or name. "
                   "Civil Service departments are among them: HubSpot holds no Jobiqo IDs for them.")

# --------------------------------------------------------------------------- API usage

FRESHNESS_HINTS = {
    "Jobiqo account": "It reaches us through the BigQuery scheduled query \"Copy jobsgopublic billing export\" "
                      "(every 6 h): check its run history in BigQuery → Scheduled queries.",
    "JGP account": "Google writes it directly. If the export was switched on recently, Google is still filling "
                   "in its history; otherwise check Billing → Billing export.",
}


def pounds(value: float) -> str:
    return f"£{value:,.2f}"


with tab_api:
    try:
        billing_rows = api_usage_rows()
    except Exception as exc:  # anything from BigQuery: keep the other tabs working
        billing_rows = None
        st.error(f"Couldn't load the Google billing data (`{BILLING_VIEW}`): {exc}")

    if billing_rows is not None and billing_rows.empty:
        st.info("No Google billing data yet.")
    elif billing_rows is not None:
        usage = api_usage.usage_frame(billing_rows, api_key_names())
        try:
            prices = api_usage.price_lists(sku_price_rows())
        except Exception as exc:  # the tab still works without list prices
            prices = None
            st.warning(f"Couldn't load Google's price list (`{PRICES_VIEW}`), so list prices and free "
                       f"allowances aren't shown: {exc}")
        gbp_history_start = usage.loc[usage["currency"] == "GBP", "day"].min()
        now_utc = datetime.now(timezone.utc)
        for fresh in api_usage.freshness(usage, now_utc):
            symbol = "€" if fresh["currency"] == "EUR" else "£" if fresh["currency"] == "GBP" else fresh["currency"]
            st.markdown(f"**{fresh['account']} ({symbol}):** data up to {helpers.uk_time(fresh['last_export'])} "
                        f"({helpers.age_label(fresh['hours'])} ago) {helpers.STATUS_LABELS[fresh['state']].split()[0]}")
            if fresh["state"] != "green":
                (st.error if fresh["state"] == "red" else st.warning)(
                    f"No new billing data for the {fresh['account']} for {helpers.age_label(fresh['hours'])}. "
                    + FRESHNESS_HINTS.get(fresh["account"], ""))

        today = now_utc.date()
        periods = api_usage.period_options(usage["day"].min().date(), today)
        a1, a2, a3, a4 = st.columns([2.2, 2.4, 2.4, 1.6])
        period_label = a1.selectbox("Period", list(periods), index=1,
                                    help="A rolling window, or a calendar month to review what it cost and why.")
        period = periods[period_label]
        projects = a2.multiselect("Project", sorted(usage["Project"].unique()), placeholder="All projects")
        apis = a3.multiselect("API", sorted(usage["API"].unique()), placeholder="All APIs")
        split = a4.selectbox("Split by", list(api_usage.SPLITS))
        past_month = isinstance(period, date) and period != today.replace(day=1)
        month_start, month_end = api_usage.allowance_month(period, today)
        month_name = f"{month_start:%B %Y}"
        # Allowances and price tiers count per billing account, so they use every project's usage
        month_used = api_usage.month_usage(usage, prices, month_start, month_end) if prices else None
        allowances = api_usage.allowance_table(usage, prices, month_start, month_end) if prices else None
        if projects:
            usage = usage[usage["Project"].isin(projects)]
        if apis:
            usage = usage[usage["API"].isin(apis)]
            if allowances is not None:
                allowances = allowances[allowances["API"].isin(apis)].reset_index(drop=True)

        tile = api_usage.tiles(usage, today)
        t1, t2, t3 = st.columns(3)
        t1.metric("This month so far", pounds(tile["month_to_date"]),
                  f"{tile['last_month_name']} to the same day: {pounds(tile['last_month_to_date'])}",
                  delta_color="off", delta_arrow="off")
        t2.metric(tile["last_month_name"], pounds(tile["last_month"]))
        t3.metric("Biggest cost this month", tile["top_api"] or helpers.DASH,
                  f"{tile['top_share']:.0%} of this month" if tile["top_api"] else None,
                  delta_color="off", delta_arrow="off")

        window, monthly = api_usage.window_for(period, today)
        chart_rows, groups = api_usage.chart_data(usage, split, window, monthly)
        if chart_rows.empty:
            st.info("No usage in this period.")
        else:
            x = (alt.X("yearmonth(period):T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0)) if monthly
                 else alt.X("yearmonthdate(period):T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0)))
            chart = alt.Chart(chart_rows).mark_bar().encode(
                x=x,
                y=alt.Y("sum(cost):Q", title="Cost (£)"),
                color=alt.Color("group:N", sort=groups, scale=alt.Scale(domain=groups),
                                legend=alt.Legend(title=None, orient="bottom", columns=2, labelLimit=420)),
                order=alt.Order("stack:Q"),
                tooltip=[alt.Tooltip("yearmonth(period):T" if monthly else "yearmonthdate(period):T",
                                     title="Month" if monthly else "Day", format="%b %Y" if monthly else "%a %d %b"),
                         alt.Tooltip("group:N", title=split),
                         alt.Tooltip("sum(cost):Q", title="Cost (£)", format=",.2f")],
            ).properties(height=360)
            st.altair_chart(chart, width="stretch")
            notes = ["The last day or two can still change: Google adds late usage after the fact."]
            if api_usage.has_estimated_rates(usage, window):
                start = "" if pd.isna(gbp_history_start) else f" from {gbp_history_start:%-d %b %Y}"
                notes.append("Some euro costs in this period use Google's GBP rate from the nearest day that has one "
                             f"(the JGP account's billing history runs{start}), so they're approximate.")
            st.caption(" ".join(notes))

        if allowances is not None:
            st.subheader(f"Free allowances, {month_name}" if past_month else "Free allowances this month")
            if allowances.empty:
                st.info(f"No free allowance was used in {month_name}." if past_month
                        else "No free allowance has been used yet this month.")
            else:
                st.dataframe(allowances, hide_index=True, width="stretch",
                             height=min(35 * (len(allowances) + 1) + 3, 420),
                             column_config={"Status": st.column_config.TextColumn(width="medium"),
                                            "Used %": st.column_config.ProgressColumn(
                                                "Used %", min_value=0, max_value=100, format="%.0f%%")})
            st.caption("Google's free usage each month, per billing account (Cloud Logging: per project), for every "
                       "project whatever the Project filter (the API filter does apply). Pick a month under Period to "
                       "see an earlier one. 🟠 at 80%; 🔴 once used up, with the day it ran out: from then on that "
                       "SKU is paid. Google resets allowances at midnight US Pacific time, so around the 1st the days "
                       "here (UTC) can be a few hours out."
                       + (" Allowances come from Google's current price list: if Google has changed one since, this "
                          "month shows today's." if past_month else ""))

        if not chart_rows.empty:
            table = api_usage.usage_table(usage, split, window, prices, month_used,
                                          f"in {month_start:%B}" if past_month else "this month")
            st.dataframe(table, hide_index=True, width="stretch", height=min(35 * (len(table) + 1) + 3, 600),
                         column_config={"Cost (£)": st.column_config.NumberColumn(format="accounting"),
                                        "Share": st.column_config.NumberColumn(format="%.1f%%")})
        st.caption(
            "What Google charges for the APIs JGP uses, from the Cloud Billing exports of both billing accounts, in GBP. "
            "The Jobiqo account (project jobsgopublic) is billed in euros and converted at Google's own daily "
            "exchange rates. Costs are net of any credits. **Usage, Price, Free usage:** shown where a row has one "
            "unit (calls and TiB don't add up). **Price** is the effective rate on paid usage. **Free usage:** "
            "usage Google charged nothing for, such as a monthly free allowance. **vs previous period:** against "
            "the same number of days just before, or for a calendar month, the whole month before. **Caller:** the API key and whether it's called from a browser "
            "or a server; for BigQuery, scheduled queries and Looker Studio reports. Google doesn't say which "
            "account ran other queries, so they're grouped as Other BigQuery use. **List price** (split by SKU): "
            "Google's current tiers from the JGP account's price list, with the month's usage when it's near a "
            "cheaper tier. Jobiqo's account paid exactly these list prices in November 2026.")

# --------------------------------------------------------------------------- Vertex AI

RESULT_COLOURS = {vertex.OK: "#643791", "Rate-limited (429)": "#f28c28", "Cancelled (499)": "#9e9e9e"}
COUNT, POUNDS_4 = "{:,.0f}", "{:,.4f}"
VERTEX_FORMATS = {"Time (UK)": "{:%a %d %b, %H:%M}", "Calls": COUNT, "Failed": COUNT, "Input tokens": COUNT,
                  "Output tokens": COUNT, "Est. cost (£)": POUNDS_4, "Cost per call (£)": "{:,.5f}"}
TIME_UNITS = {"min": ("yearmonthdatehoursminutes", "%d %b %H:%M", "%a %d %b, %H:%M"),
              "h": ("yearmonthdatehours", "%d %b %H:00", "%a %d %b, %H:00"),
              "D": ("yearmonthdate", "%d %b", "%a %d %b")}


def vertex_table(table: pd.DataFrame, max_height: int) -> None:
    """Counts with thousands separators, £ to 4 places (calls cost fractions of a penny), dashes for
    missing values; the numbers underneath stay numeric, so columns still sort."""
    formats = {column: fmt for column, fmt in VERTEX_FORMATS.items() if column in table.columns}
    st.dataframe(table.style.format(na_rep=helpers.DASH).format(formats, na_rep=helpers.DASH), hide_index=True, width="stretch",
                 height=min(35 * (len(table) + 1) + 3, max_height))


def pence(value) -> str:
    """Cost per call: pence under £1, with enough places that a fraction of a penny still shows."""
    if value is None or pd.isna(value):
        return helpers.DASH
    return pounds(value) if value >= 1 else f"{value * 100:,.2f}p" if value >= 0.0001 else "<0.01p"


with tab_vertex:
    try:
        vertex_calls = vertex.calls_frame(vertex_series(vertex.CALLS_METRIC))
        vertex_tokens = vertex.tokens_frame(vertex_series(vertex.TOKENS_METRIC))
    except Exception as exc:  # anything from Cloud Monitoring: keep the other tabs working
        vertex_calls = None
        st.error(f"Couldn't read the Vertex AI calls from Cloud Monitoring: {exc}. The dashboard's service account "
                 f"needs the Monitoring Viewer role on {', '.join(vertex.PROJECTS)}.")

    if vertex_calls is not None and vertex_calls.empty and vertex_tokens.empty:
        st.info("Cloud Monitoring has no Vertex AI calls for these projects.")
    elif vertex_calls is not None:
        try:
            vertex_billing = api_usage_rows()
        except Exception as exc:  # the calls still show; only costs need billing
            vertex_billing = None
            st.warning(f"Couldn't load the billing data (`{BILLING_VIEW}`), so costs aren't shown: {exc}")
        token_prices = vertex.token_prices(vertex_billing) if vertex_billing is not None else {}
        vertex_tokens = vertex.priced(vertex_tokens, token_prices)

        v1, v2, v3 = st.columns([2, 2.5, 3.5])
        vertex_period = v1.selectbox("Period", list(vertex.PERIODS), index=1, key="vertex_period")
        vertex_projects = v2.multiselect("Project", sorted(set(vertex_calls["Project"]) | set(vertex_tokens["Project"])),
                                         placeholder="All projects", key="vertex_projects")
        if vertex_projects:
            vertex_calls = vertex_calls[vertex_calls["Project"].isin(vertex_projects)]
            vertex_tokens = vertex_tokens[vertex_tokens["Project"].isin(vertex_projects)]
        vertex_models = v3.multiselect("Model", sorted(set(vertex_calls["Model"]) | set(vertex_tokens["Model"])),
                                       placeholder="All models", key="vertex_models")
        if vertex_models:
            vertex_calls = vertex_calls[vertex_calls["Model"].isin(vertex_models)]
            vertex_tokens = vertex_tokens[vertex_tokens["Model"].isin(vertex_models)]

        now_utc = datetime.now(timezone.utc)
        first_seen = pd.concat([vertex_calls["time"], vertex_tokens["time"]]).min()
        start = vertex.window_start(vertex_period, now_utc, None if pd.isna(first_seen) else first_seen.to_pydatetime())
        calls, tokens = vertex.within(vertex_calls, start), vertex.within(vertex_tokens, start)

        tile = vertex.tiles(calls, tokens)
        t1, t2, t3, t4, t5 = st.columns(5)
        t1.metric("Calls", f"{tile['calls']:,.0f}")
        t2.metric("Failed calls", f"{tile['failed']:,.0f}",
                  help="Refused (e.g. rate-limited, 429) or errored. They use no tokens and cost nothing.")
        t3.metric("Estimated cost", helpers.DASH if pd.isna(tile["cost"]) else pounds(tile["cost"]))
        t4.metric("Cost per call", pence(tile["cost_per_call"]), help="Estimated cost ÷ successful calls.")
        t5.metric("Tokens per call", helpers.DASH if tile["input_per_call"] is None else
                  f"{tile['input_per_call']:,.0f} in · {tile['output_per_call']:,.0f} out")

        bucket = vertex.PERIODS[vertex_period][1]
        cost_rows, result_rows = vertex.chart_frames(calls, tokens, bucket)
        if cost_rows.empty:
            st.info("No Vertex AI calls in this period.")
        else:
            unit, axis_format, tip_format = TIME_UNITS[bucket]
            x = alt.X(f"{unit}(time):T", title=None, axis=alt.Axis(format=axis_format, labelAngle=0))
            when = alt.Tooltip(f"{unit}(time):T", title=f"{vertex.BUCKET_WORDS[bucket].capitalize()} (UK)",
                               format=tip_format)
            tooltip = [when, alt.Tooltip("Project:N"), alt.Tooltip("Model:N"),
                       alt.Tooltip("calls:Q", title="Calls", format=",.0f"),
                       alt.Tooltip("input:Q", title="Input tokens", format=",.0f"),
                       alt.Tooltip("output:Q", title="Output tokens", format=",.0f"),
                       alt.Tooltip("cost:Q", title="Est. cost (£)", format=",.4f")]
            if bucket != "min":  # a call's tokens can straddle two minutes, so per call only per hour or day
                tooltip.append(alt.Tooltip("cost_per_call:Q", title="Cost per call (£)", format=",.4f"))
            colour = alt.Color("Model:N", legend=alt.Legend(title=None, orient="bottom", columns=3, labelLimit=320))
            base = alt.Chart(cost_rows).encode(x=x, color=colour, tooltip=tooltip)
            cost_chart = (base.mark_circle(opacity=0.8).encode(
                              y=alt.Y("cost:Q", title="Est. cost (£)"),
                              size=alt.Size("calls:Q", title="Calls", legend=None, scale=alt.Scale(range=[40, 400])))
                          if bucket == "min" else
                          base.mark_bar().encode(y=alt.Y("sum(cost):Q", title="Est. cost (£)")))
            st.markdown(f"**Cost per {vertex.BUCKET_WORDS[bucket]}**")
            st.altair_chart(cost_chart.properties(height=320), width="stretch")

            results = sorted(result_rows["Result"].unique(), key=lambda r: (r != vertex.OK, r))
            result_colour = alt.Color("Result:N", sort=results, scale=alt.Scale(
                domain=results, range=[RESULT_COLOURS.get(r, "#d62728") for r in results]),
                legend=alt.Legend(title=None, orient="bottom"))
            calls_chart = alt.Chart(result_rows).mark_bar().encode(
                x=x, y=alt.Y("sum(calls):Q", title="Calls"), color=result_colour,
                tooltip=[when, alt.Tooltip("Result:N"), alt.Tooltip("sum(calls):Q", title="Calls", format=",.0f")])
            st.markdown(f"**Calls per {vertex.BUCKET_WORDS[bucket]}**")
            st.altair_chart(calls_chart.properties(height=220), width="stretch")

            if vertex_billing is not None:
                project_ids = sorted(set(calls["project_id"]) | set(tokens["project_id"]))
                # whole days of tokens: the bill counts whole UTC days, the period starts mid-day
                check = vertex.reconcile(vertex_tokens, vertex_billing, project_ids, start, vertex_models)
                if check is None:
                    st.caption("Google hasn't billed any of this period yet (the billing export runs about a day "
                               "behind), so the cost is an estimate at the prices it billed before.")
                else:
                    days = (f"{check['first_day']:%-d %b}" if check["first_day"] == check["last_day"]
                            else f"{check['first_day']:%-d %b} to {check['last_day']:%-d %b}")
                    st.caption(f"**Check against the bill:** for {days} (UTC days the billing export has finished), "
                               f"Google billed {pounds(check['billed'])} and the estimate here comes to "
                               f"{pounds(check['estimated'])}. Later calls are estimates until the bill catches up.")

            st.subheader("By model")
            models = vertex.model_table(calls, tokens, token_prices)
            vertex_table(models, 420)
            unpriced = vertex.unpriced_models(tokens)
            if unpriced:
                st.caption(f"No cost for {', '.join(unpriced)}: Google has never billed these models on our accounts "
                           "(usually because the usage was free), so there's no price to apply.")

            st.subheader("Call log (by minute)")
            log = vertex.call_log(calls, tokens)
            vertex_table(log, 500)

        st.caption(
            "Every Vertex AI (Gemini) call made from our Google Cloud projects, from Cloud Monitoring: "
            f"{', '.join(f'**{name}** = {project}' for project, name in vertex.PROJECTS.items())}. Google records "
            "calls per minute (it keeps no list of individual requests), so one row in the call log is usually one "
            "call. A call's input tokens are counted when it arrives and its output when the answer finishes, often "
            "the next minute: a minute with tokens but no calls is the end of an earlier call. **Estimated cost:** "
            "tokens × the average price Google has billed us for that model and project (blending any free usage and "
            "global/regional rates), so it should match the bill to within a penny; tokens Google bills as cached "
            "are counted at the full input price. Costs are read live (refreshed every 15 minutes); the API usage "
            "tab shows the billed cost once the billing export has it.")

st.caption(f"Dataset `{settings.bq_project}.{DATASET}` · statuses as of {helpers.uk_time(last_run)} UK time")
