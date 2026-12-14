"""Headless tests for the dashboard's display logic. Every table is also serialised with
pyarrow, the path st.dataframe takes, because a column that pandas holds happily can still
render blank in Streamlit (JPD lesson, 2026-07-09)."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pyarrow as pa
import pytest

from dashboard import helpers

UTC = timezone.utc


def ts(*args):
    return pd.Timestamp(datetime(*args, tzinfo=UTC))


class TestTimes:
    @pytest.mark.parametrize("utc, uk", [
        (ts(2026, 9, 29, 13, 16), "Tue 29 Sep, 14:16"),     # BST
        (ts(2026, 10, 25, 0, 30), "Sun 25 Oct, 01:30"),     # last half hour of BST
        (ts(2026, 10, 25, 12, 0), "Sun 25 Oct, 12:00"),     # GMT after the clocks go back
    ])
    def test_uk_time_across_the_end_of_bst(self, utc, uk):
        assert helpers.uk_time(utc) == uk

    @pytest.mark.parametrize("value", [None, pd.NaT, float("nan")])
    def test_missing_time_is_a_dash(self, value):
        assert helpers.uk_time(value) == helpers.DASH

    @pytest.mark.parametrize("hours, label", [(0.5, "30 min"), (5.26, "5.3 h"), (72, "3.0 days"), (None, "—")])
    def test_age_labels(self, hours, label):
        assert helpers.age_label(hours) == label

    @pytest.mark.parametrize("hours_ago, state", [(0.5, "green"), (2.5, "orange"), (5, "red")])
    def test_monitor_state(self, hours_ago, state):
        now = datetime(2026, 9, 29, 12, tzinfo=UTC)
        assert helpers.monitor_state(now - timedelta(hours=hours_ago), now, 2, 4) == state

    @pytest.mark.parametrize("orange, red, label", [(26.0, 32.0, "26 h / 32 h"), (2.5, 5, "2.5 h / 5 h"),
                                                   (None, None, "—"), (float("nan"), 5, "—")])
    def test_thresholds_label(self, orange, red, label):
        assert helpers.thresholds_label(orange, red) == label

    def test_no_run_at_all_is_red(self):
        assert helpers.monitor_state(None, ts(2026, 9, 29, 12), 2, 4) == "red"


def status_frame():
    rows = [
        dict(scope="civil_service_jobs_uk.xml", label="JGP scrape | Civil Service Jobs UK", show=True, imported=True, configured=True,
             status="green", build_ts=ts(2026, 9, 29, 11, 48), age_hours=1.5, orange_hours=26.0, red_hours=32.0, jobs=1307, employers=105, error=None, note=None, export_status=None),
        dict(scope="jgp_scraping_feed.xml", label="JGP scrape", show=True, imported=True, configured=True,
             status="red", build_ts=ts(2026, 9, 28, 18, 2), age_hours=17.5, orange_hours=3.0, red_hours=5.0, jobs=818, employers=45, error=None, note=None, export_status=None),
        dict(scope="jgp_tribepad_feed.xml", label="JGP Tribepad", show=True, imported=False, configured=True,
             status="green", build_ts=ts(2026, 9, 29, 11, 48), age_hours=1.5, orange_hours=26.0, red_hours=32.0, jobs=388, employers=14, error=None, note=None, export_status=None),
        dict(scope="new_feed.xml", label="new_feed.xml", show=True, imported=True, configured=False,
             status="error", build_ts=pd.NaT, age_hours=None, orange_hours=26.0, red_hours=32.0, jobs=None, employers=None, error="HTTP 404", note=None, export_status=None),
        dict(scope="jobiqo_export", label="Jobiqo export (Appcast)", show=None, imported=None, configured=None,
             status="green", build_ts=ts(2026, 9, 29, 13, 2), age_hours=0.2, orange_hours=6.0, red_hours=12.0, jobs=7915, employers=446, error=None, note=None, export_status="ok"),
        dict(scope="ALL", label="All feeds", show=None, imported=None, configured=None, status=None, build_ts=pd.NaT,
             age_hours=None, orange_hours=None, red_hours=None, jobs=8624, employers=445, error=None, note=None, export_status="ok"),
    ]
    return pd.DataFrame(rows)


def test_incoming_table_with_total_row():
    table = helpers.incoming_table(status_frame())
    assert list(table["Feed"]) == ["new_feed.xml", "JGP scrape", "JGP scrape | Civil Service Jobs UK", "JGP Tribepad",
                                   "Total"]   # the export and the ALL row are not incoming rows
    new = table.iloc[0]
    assert new["Status"] == "⚠️ Error" and "HTTP 404" in new["Notes"] and "not in config" in new["Notes"]
    assert "not imported" not in new["Notes"]
    assert table.iloc[1]["Status"] == "🔴 Stale" and table.iloc[1]["Last built"] == "Mon 28 Sep, 19:02"
    assert table.iloc[1]["Orange / red after"] == "3 h / 5 h" and table.iloc[2]["Orange / red after"] == "26 h / 32 h"
    assert table.iloc[-1]["Orange / red after"] == ""      # the Total row has no thresholds
    tribepad = table.iloc[3]
    assert (tribepad["Jobs"], tribepad["Notes"]) == ("388", "not imported by Jobiqo")
    total = table.iloc[-1]
    assert (total["Jobs"], total["Employers"]) == ("2,125", "150")    # 818 + 1,307 and 45 + 105: no Tribepad
    pa.Table.from_pandas(table)


def test_hidden_feed_is_not_listed():
    status = status_frame()
    status.loc[status["scope"] == "jgp_tribepad_feed.xml", "show"] = False
    assert "JGP Tribepad" not in set(helpers.incoming_table(status)["Feed"])


def test_outgoing_table_counts_export_employers():
    table = helpers.outgoing_table(status_frame())
    assert list(table["Feed"]) == ["Jobiqo export (what's live on the board)", "Total"]
    assert (table.iloc[0]["Employers"], table.iloc[1]["Jobs"]) == ("446", "7,915")
    assert table.iloc[0]["Orange / red after"] == "6 h / 12 h"
    pa.Table.from_pandas(table)


def summary_frame():
    return pd.DataFrame([
        dict(scope="jgp_ats_feed.xml", label="JGP ATS feed", employers_total=167, employers_added=1, employers_removed=0,
             vacancies_total=825, vacancies_added=9, vacancies_removed=4, live=808, not_reaching=2, duplicates=None,
             prev_version_ts=ts(2026, 9, 29, 10, 17)),
        dict(scope="jgp_backfill_feed_v1.xml", label="JGP scrape | JGP Backfill", employers_total=33, employers_added=None,
             employers_removed=None, vacancies_total=704, vacancies_added=None, vacancies_removed=None, live=704,
             not_reaching=0, duplicates=None, prev_version_ts=pd.NaT),
        dict(scope="ALL", label="All feeds", employers_total=190, employers_added=0, employers_removed=0,
             vacancies_total=1446, vacancies_added=0, vacancies_removed=0, live=1512, not_reaching=2, duplicates=83,
             prev_version_ts=pd.NaT),
    ])


def test_summary_table_has_no_all_row_and_a_plain_total():
    table = helpers.summary_table(summary_frame())
    assert list(table["Feed"]) == ["JGP ATS feed", "JGP scrape | JGP Backfill", "Total"]
    total = table.iloc[-1]
    assert (total["Employers"], total["Vacancies"], total["Live on Jobiqo"]) == ("200", "1,529", "1,512")
    assert (total["Vacancies added"], total["Not reaching Jobiqo"], total["Changes since"]) == ("9", "2", "")
    assert table.iloc[1]["Vacancies added"] == helpers.DASH and table.iloc[1]["Changes since"] == "first check"
    assert table.iloc[0]["Changes since"] == "Tue 29 Sep, 11:17"
    pa.Table.from_pandas(table)


def test_summary_totals_are_plain_sums_plus_duplicates():
    totals = helpers.summary_totals(summary_frame())
    assert (totals["employers"], totals["vacancies"], totals["live"], totals["duplicates"]) == (200, 1529, 1512, 83)


def employers_frame():
    base = dict(label="JGP scrape", show=True, jobs_prev=10, jobs_now=10, on_jobiqo=10, expired=0, removed_unexpected=0,
                removed_no_close=0, moved=0, not_reaching=0, not_imported=None, still_showing=True, last_seen_ts=pd.NaT,
                this_check_ts=ts(2026, 9, 29, 9, 2), last_check_ts=ts(2026, 9, 28, 9, 2))
    return pd.DataFrame([
        {**base, "org_name": "Kent County Council"},
        {**base, "org_name": "Surrey County Council", "jobs_prev": 67, "jobs_now": 0, "removed_unexpected": 67,
         "still_showing": False, "last_seen_ts": ts(2026, 9, 28, 9, 2)},
        {**base, "org_name": "Medway Council", "not_reaching": 3},
        {**base, "org_name": "Hidden Org", "label": "JGP Hidden", "show": False, "removed_unexpected": 5},
        # A feed Jobiqo doesn't import: its missing jobs are "not imported", which isn't an issue.
        {**base, "org_name": "Tribepad Only Trust", "label": "JGP Tribepad", "on_jobiqo": 4, "not_reaching": None,
         "not_imported": 6},
        {**base, "org_name": "Milton Keynes Council", "label": "JGP scrape | JGP Backfill", "jobs_prev": 28,
         "jobs_now": 12, "removed_no_close": 17},
        # A feed's first version: nothing to compare yet, so the counts are NULL (pd.NA from BigQuery).
        {**base, "org_name": "Greenwich First Check", "label": "JGP scrape | JGP London", "jobs_prev": None,
         "expired": None, "removed_unexpected": None, "removed_no_close": None, "moved": None, "not_reaching": None,
         "on_jobiqo": None},
    ])


def test_issues_only_flags_vanished_early_removals_and_gaps_not_undated_removals():
    table = helpers.employers_table(employers_frame(), issues_only=True)
    assert list(table["Employer"]) == ["Surrey County Council", "Medway Council"]  # first-version NAs aren't issues
    assert table.iloc[0]["Showing"] == "❌ No (last seen Mon 28 Sep, 10:02)"
    pa.Table.from_pandas(table)


def test_all_employers_with_filters():
    table = helpers.employers_table(employers_frame(), feeds=["JGP scrape"], search="council")
    assert set(table["Employer"]) == {"Kent County Council", "Surrey County Council", "Medway Council"}
    assert helpers.employers_table(employers_frame(), search="milton").iloc[0]["Removed (no closing date)"] == 17
    cols = list(table.columns)
    assert cols.index("On Jobiqo") == cols.index("Jobs this check") + 1
    pa.Table.from_pandas(table)


def test_not_imported_is_shown_but_not_an_issue():
    table = helpers.employers_table(employers_frame(), feeds=["JGP Tribepad"])
    (r,) = table.to_dict("records")
    assert (r["Employer"], r["Not imported"], r["On Jobiqo"]) == ("Tribepad Only Trust", 6, 4)
    assert pd.isna(r["Not reaching Jobiqo"])
    assert helpers.employers_table(employers_frame(), feeds=["JGP Tribepad"], issues_only=True).empty
    cols = list(table.columns)
    assert cols.index("Not imported") == cols.index("Not reaching Jobiqo") + 1
    pa.Table.from_pandas(table)


def test_no_issues_gives_an_empty_table_that_still_serialises():
    frame = employers_frame().iloc[[0]]
    table = helpers.employers_table(frame, issues_only=True)
    assert table.empty
    pa.Table.from_pandas(table)


def duplicates_frame():
    rows = []
    for gid, basis, emp, title, copies in (("g1", "same URL", "Coventry City Council", "Social Worker", (True, True)),
                                            ("g2", "same reference", "Lincolnshire County Council", "Care Assistant", (True, False))):
        for (source, label), live in zip((("jgp_ats_feed.xml", "JGP ATS feed"),
                                          ("jgp_backfill_feed_v1.xml", "JGP scrape | JGP Backfill")), copies):
            rows.append(dict(group_id=gid, basis=basis, source=source, label=label, job_id=f"{gid}-{source}",
                             org_key="jgp:1", org_name=emp, title=title, live=live))
    return pd.DataFrame(rows)


def test_duplicates_table_one_row_per_vacancy():
    table = helpers.duplicates_table(duplicates_frame())
    assert list(table["Employer"]) == ["Coventry City Council", "Lincolnshire County Council"]
    assert list(table["Copies live on Jobiqo"]) == ["2 of 2", "1 of 2"]
    assert table.iloc[0]["Feeds"] == "JGP ATS feed + JGP scrape | JGP Backfill"
    assert helpers.live_twice(duplicates_frame()) == 1
    assert list(helpers.duplicates_table(duplicates_frame(), search="care")["Vacancy"]) == ["Care Assistant"]
    pa.Table.from_pandas(table)


def test_duplicates_table_empty_and_unknown_live():
    assert helpers.duplicates_table(pd.DataFrame()).empty
    unknown = duplicates_frame().assign(live=None)
    assert set(helpers.duplicates_table(unknown)["Copies live on Jobiqo"]) == {"unknown"}
    assert helpers.live_twice(unknown) is None


def clients_frame():
    base = dict(status="active", status_since=ts(2026, 12, 10, 16, 51), output_feed="JGP ATS", job_boards="jobsgopublic",
                capture_methods="Ats client", client_ids=None, feeds=None, feed_names=None, feed_jobs=0,
                feed_jobs_on_jobiqo=None, jobiqo_jobs=0, last_in_feed_ts=None, jobs_status="never_seen")
    return pd.DataFrame([
        {**base, "jobiqo_org_id": 934, "jobiqo_org_name": "Sefton Council", "client_ids": "1201, 1202",
         "feeds": "JGP ATS feed", "feed_names": "Sefton MBC", "feed_jobs": 29, "feed_jobs_on_jobiqo": 29,
         "jobiqo_jobs": 30, "jobs_status": "in_feeds"},
        {**base, "jobiqo_org_id": 4204, "jobiqo_org_name": "HM Prison and Probation Service", "status": "dormant",
         "capture_methods": "Civil service scrape", "client_ids": "0a1b2c", "feeds": "JGP scrape | Civil Service Jobs UK",
         "feed_names": "HM Prison and Probation Service", "feed_jobs": 40, "jobiqo_jobs": 40, "jobs_status": "in_feeds"},
        {**base, "jobiqo_org_id": 501, "jobiqo_org_name": "Lapsed Borough", "jobs_status": "last_seen",
         "last_in_feed_ts": ts(2026, 12, 1, 6)},
        {**base, "jobiqo_org_id": 502, "jobiqo_org_name": "Long Gone Trust", "jobs_status": "last_seen",
         "last_in_feed_ts": ts(2026, 10, 1, 6)},
        {**base, "jobiqo_org_id": 503, "jobiqo_org_name": "Never Posted Ltd"},
        {**base, "jobiqo_org_id": 504, "jobiqo_org_name": "Direct Poster", "jobiqo_jobs": 2, "jobs_status": "jobiqo_only"},
        {**base, "jobiqo_org_id": 505, "jobiqo_org_name": "Quiet Council", "status": "dormant"},
        {**base, "jobiqo_org_id": 506, "jobiqo_org_name": "Old Merged Trust", "status": "merged"},
        {**base, "jobiqo_org_id": 507, "jobiqo_org_name": "Wound Up Trust", "status": "dissolved_posting",
         "feed_jobs": 3, "jobs_status": "in_feeds"},
    ])


def test_clients_to_check_come_first_in_order():
    table = helpers.clients_table(clients_frame())
    assert list(table["Client"][:4]) == ["HM Prison and Probation Service", "Lapsed Borough", "Long Gone Trust",
                                         "Never Posted Ltd"]          # not active + jobs; active, most recently seen
    assert list(table["To check"][:4]) == [helpers.NOT_ACTIVE_WITH_JOBS] + [helpers.ACTIVE_NO_JOBS] * 3
    assert set(table["To check"][4:]) == {""}       # dissolved but still posting, dormant with none: as expected
    sefton = table[table["Client"] == "Sefton Council"].iloc[0]
    assert (sefton["Jobiqo ID"], sefton["Status"], sefton["Jobs"], sefton["Feed jobs"], sefton["On Jobiqo"],
            sefton["Name in feeds"], sefton["Status since"]) == \
        ("934", "Active", "In a feed", 29, 30, "Sefton MBC", "Thu 10 Dec")
    assert table[table["Client"] == "Lapsed Borough"].iloc[0]["Jobs"] == "Not now (last in a feed Tue 01 Dec)"
    hmpps = table[table["Client"] == "HM Prison and Probation Service"].iloc[0]
    assert hmpps["Name in feeds"] == ""             # same as the registry's name: not repeated
    pa.Table.from_pandas(table)


def test_clients_filters_and_search():
    frame = clients_frame()
    ids = lambda table: list(table["Jobiqo ID"])  # noqa: E731
    assert ids(helpers.clients_table(frame, check_only=True)) == ["4204", "501", "502", "503"]
    assert set(ids(helpers.clients_table(frame, statuses=["Dormant"]))) == {"4204", "505"}
    assert ids(helpers.clients_table(frame, jobs=["Only on Jobiqo"])) == ["504"]
    assert ids(helpers.clients_table(frame, search="sefton mbc")) == ["934"]     # the feed's name
    assert ids(helpers.clients_table(frame, search="1202")) == ["934"]          # a client ID (ATS account)
    assert ids(helpers.clients_table(frame, search="4204")) == ["4204"]         # the Jobiqo ID
    assert helpers.clients_table(pd.DataFrame()).empty
    assert helpers.client_status_options(frame) == ["Active", "Dormant", "Dissolved, still posting", "Merged"]


def feed_employers_frame():
    return pd.DataFrame([
        dict(org_key="jgp:934", org_name="Sefton Council", label="JGP ATS feed", show=True, jobs_now=29, on_jobiqo=29),
        dict(org_key="cs:4204", org_name="HM Prison and Probation Service", label="JGP scrape | Civil Service Jobs UK",
             show=True, jobs_now=40, on_jobiqo=40),
        dict(org_key="jgp:88", org_name="Unknown Trust", label="JGP ATS feed", show=True, jobs_now=3, on_jobiqo=2),
        dict(org_key="jgp:88", org_name="Unknown Trust", label="JGP scrape", show=True, jobs_now=2, on_jobiqo=None),
        dict(org_key="none:", org_name="", label="JGP ATS feed", show=True, jobs_now=1, on_jobiqo=0),
        dict(org_key="jgp:99", org_name="Gone Away Council", label="JGP scrape", show=True, jobs_now=0, on_jobiqo=None),
        dict(org_key="jgp:77", org_name="Hidden Feed Org", label="JGP Hidden", show=False, jobs_now=5, on_jobiqo=5),
    ])


def test_employers_are_named_as_the_registry_names_them():
    employers = pd.DataFrame([
        dict(org_key="jgp:1338", org_name="Borough Council of Wellingborough", label="JGP Tribepad", show=True,
             still_showing=False, last_seen_ts=ts(2026, 12, 7, 17, 31), jobs_prev=None, jobs_now=0, on_jobiqo=None,
             expired=None, removed_unexpected=None, removed_no_close=None, moved=None, not_reaching=None,
             not_imported=None, this_check_ts=ts(2026, 12, 14, 12, 48), last_check_ts=None),
        dict(org_key="jgp:1338", org_name="North Northamptonshire Council", label="JGP scrape", show=True,
             still_showing=True, last_seen_ts=None, jobs_prev=23, jobs_now=23, on_jobiqo=23, expired=0,
             removed_unexpected=0, removed_no_close=0, moved=0, not_reaching=0, not_imported=None,
             this_check_ts=ts(2026, 12, 14, 12, 48), last_check_ts=ts(2026, 12, 14, 8, 18)),
        dict(org_key="jgp:9999", org_name="Not A Client Yet", label="JGP scrape", show=True, still_showing=True,
             last_seen_ts=None, jobs_prev=1, jobs_now=1, on_jobiqo=1, expired=0, removed_unexpected=0,
             removed_no_close=0, moved=0, not_reaching=0, not_imported=None,
             this_check_ts=ts(2026, 12, 14, 12, 48), last_check_ts=ts(2026, 12, 14, 8, 18)),
    ])
    clients = pd.DataFrame([dict(jobiqo_org_id=1338, jobiqo_org_name="North Northamptonshire Council")])
    table = helpers.employers_table(employers, clients=clients)
    assert list(zip(table["Employer"], table["Name in feed"], table["Feed"])) == [
        ("North Northamptonshire Council", "Borough Council of Wellingborough", "JGP Tribepad"),   # still an issue
        ("North Northamptonshire Council", "", "JGP scrape"),
        ("Not A Client Yet", "", "JGP scrape")]                     # not in the registry: the feed's name
    assert list(helpers.employers_table(employers, search="wellingborough", clients=clients)["Feed"]) == ["JGP Tribepad"]
    assert len(helpers.employers_table(employers, search="north northamptonshire", clients=clients)) == 2
    assert list(helpers.employers_table(employers)["Employer"])[0] == "Borough Council of Wellingborough"  # no registry
    pa.Table.from_pandas(table)


def test_feed_employers_not_in_registry():
    table = helpers.employers_not_in_registry(feed_employers_frame(), clients_frame())
    assert list(table["Employer"]) == ["Unknown Trust", "(no organisation)"]   # cs:4204 is client 4204
    trust = table.iloc[0]
    assert (trust["Jobiqo ID"], trust["Feeds"], trust["Jobs now"], trust["On Jobiqo"]) == \
        ("88", "JGP ATS feed, JGP scrape", 5, 2)
    assert table.iloc[1]["Jobiqo ID"] == helpers.DASH
    assert list(helpers.employers_not_in_registry(feed_employers_frame(), clients_frame(), "trust")["Employer"]) == \
        ["Unknown Trust"]
    pa.Table.from_pandas(table)


def feed_ids_frame():
    return pd.DataFrame([
        dict(label="JGP ATS feed", source="jgp_ats_feed.xml", ats_org_id="9001", org_key="jgp:9774", org_name="Parkside Care",
             jobs=3, registry_jobiqo_org_id=9193, registry_jobiqo_org_name="Parkside Children's Trust",
             capture_method="Ats client", problem="maps_elsewhere"),
        dict(label="JGP ATS feed", source="jgp_ats_feed.xml", ats_org_id="9002", org_key="jgp:9012", org_name="New Client",
             jobs=1, registry_jobiqo_org_id=None, registry_jobiqo_org_name=None, capture_method=None,
             problem="not_in_registry"),
    ])


def test_feed_ids_table():
    table = helpers.feed_ids_table(feed_ids_frame())
    assert list(table["ATS account"]) == ["9001", "9002"]
    assert list(table["Registry says"]) == ["Parkside Children's Trust (9193)", ""]
    assert list(table["Employer in the feed"]) == ["Parkside Care (9774)", "New Client (9012)"]
    assert table.iloc[1]["Problem"] == "Not in the registry"
    assert list(helpers.feed_ids_table(feed_ids_frame(), search="9002")["ATS account"]) == ["9002"]
    assert helpers.feed_ids_table(feed_ids_frame().iloc[0:0]).empty
    pa.Table.from_pandas(table)


def test_clients_totals():
    totals = helpers.clients_totals(clients_frame(), feed_employers_frame(), feed_ids_frame())
    assert totals == {"active": 5, "active_no_jobs": 3, "not_active_with_jobs": 1, "employers_not_in_registry": 2,
                      "feed_ids": 2}


def new_vacancy_rows():
    return pd.DataFrame([
        dict(day="2026-11-09", feed="JGP ATS feed", new_vacancies=55),
        dict(day="2026-11-09", feed="Made on Jobiqo", new_vacancies=2),
        dict(day="2026-11-07", feed="JGP scrape | JGP Backfill (v3)", new_vacancies=358),
        dict(day="2026-11-07", feed="JGP ATS feed", new_vacancies=1),
    ])


def test_new_vacancy_groups_put_feeds_by_size_then_non_feed_groups():
    assert helpers.new_vacancy_groups(new_vacancy_rows()) == [
        "JGP scrape | JGP Backfill (v3)", "JGP ATS feed", "Made on Jobiqo"]


def test_new_vacancies_table_rows_are_days_newest_first_with_a_total():
    table = helpers.new_vacancies_table(new_vacancy_rows())
    assert list(table.columns) == ["Day", "JGP scrape | JGP Backfill (v3)", "JGP ATS feed", "Made on Jobiqo", "Total"]
    assert list(table["Day"]) == ["Mon 09 Nov", "Sun 08 Nov", "Sat 07 Nov"]     # the empty Sunday is a row of 0s
    assert table.iloc[0][1:].tolist() == [0, 55, 2, 57]
    assert table.iloc[1][1:].tolist() == [0, 0, 0, 0]
    assert table.iloc[2][1:].tolist() == [358, 1, 0, 359]
    pa.Table.from_pandas(table)


def test_new_vacancies_chart_data_stacks_in_column_order():
    data = helpers.new_vacancies_chart_data(new_vacancy_rows())
    assert data.set_index("feed")["stack"].to_dict() == {
        "JGP scrape | JGP Backfill (v3)": 0, "JGP ATS feed": 1, "Made on Jobiqo": 2}
    assert str(data["day"].dtype).startswith("datetime64")


def test_new_vacancies_table_empty():
    assert list(helpers.new_vacancies_table(new_vacancy_rows().iloc[0:0]).columns) == ["Day", "Total"]
