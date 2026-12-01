"""Headless tests for the API usage tab's display logic (dashboard/api_usage.py). Rows mimic
billing_data.v_api_usage; every table is also serialised with pyarrow, the path st.dataframe takes."""
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pyarrow as pa
import pytest

from dashboard import api_usage
from dashboard.helpers import DASH

UTC = timezone.utc
TODAY = date(2026, 11, 28)


def row(day, service, sku, unit, units, cost, *, project="jobsgopublic", account="Jobiqo account", currency="EUR",
        key=None, platform=None, caller=None, estimated=False, export=datetime(2026, 11, 28, 3, tzinfo=UTC)):
    return dict(day=day, account=account, currency=currency, project_id=project, project_name=project,
                service=service, sku_id=f"{service}|{sku}", sku=sku, unit=unit, key_suffix=key, platform=platform, caller=caller,
                rate_estimated=estimated, units=units, cost_native=cost, cost_gbp=cost, last_export=export)


def places(day, units, cost, **kw):
    return row(day, "Places API", "Place Details", "count", units, cost, key="Ab12", platform="browser",
               caller="API key", **kw)


def usage_rows():
    return pd.DataFrame([
        # current 30 days (30 Oct .. 28 Nov)
        places(date(2026, 11, 20), 2000, 30.0),
        places(date(2026, 11, 27), 1000, 0.0),                       # inside the free allowance
        row(date(2026, 11, 21), "Geocoding API", "Geocoding", "count", 500, 0.0, key="Cd34", platform="server",
            caller="API key"),
        row(date(2026, 11, 22), "BigQuery", "Analysis", "tebibyte", 0.5, 3.0, caller="Scheduled queries"),
        row(date(2026, 11, 22), "BigQuery", "Active Logical Storage", "gibibyte month", 10, 1.0,
            caller="Other BigQuery use"),
        row(date(2026, 11, 23), "Vertex AI", "Gemini Flash Lite Output", "count", 9000, 0.02,
            project="Site monitoring", account="JGP account", currency="GBP"),
        # previous 30 days (30 Sep .. 29 Oct)
        places(date(2026, 10, 15), 1500, 24.0),
        row(date(2026, 10, 16), "BigQuery", "Analysis", "tebibyte", 0.5, 4.0, caller="Scheduled queries"),
    ])


@pytest.fixture
def frame():
    return api_usage.usage_frame(usage_rows(), names={"Cd34": "Feed geocoder"})


def test_usage_frame_labels_keys_callers_and_free_units(frame):
    geocoding = frame[frame["service"] == "Geocoding API"].iloc[0]
    assert geocoding["API key"] == "Feed geocoder (…Cd34)"             # friendly name from secrets
    assert geocoding["Caller"] == "Feed geocoder (…Cd34)"
    detail = frame[frame["service"] == "Places API"].iloc[0]
    assert detail["API key"] == "…Ab12 (browser)"
    vertex = frame[frame["service"] == "Vertex AI"].iloc[0]
    assert vertex["API key"] == "No API key" and vertex["Caller"] == "Not labelled"
    assert frame.loc[frame["cost_native"] == 0, "free_units"].tolist() == frame.loc[frame["cost_native"] == 0, "units"].tolist()
    assert frame.loc[frame["cost_native"] > 0, "free_units"].eq(0).all()


def test_period_window_and_previous_period():
    w = api_usage.period_window(TODAY, 30)
    assert (w.start, w.end) == (date(2026, 10, 30), TODAY)
    assert (w.prev_start, w.prev_end) == (date(2026, 9, 30), date(2026, 10, 29))


@pytest.mark.parametrize("today, start, prev_start, prev_end", [
    (TODAY, date(2025, 12, 1), date(2024, 12, 1), date(2025, 11, 30)),
    (date(2027, 1, 15), date(2026, 2, 1), date(2025, 2, 1), date(2026, 1, 31)),
])
def test_twelve_months_start_on_the_first_of_a_month(today, start, prev_start, prev_end):
    window, monthly = api_usage.window_for(None, today)
    assert monthly and (window.start, window.end, window.prev_start, window.prev_end) == (start, today, prev_start, prev_end)


def test_day_periods_are_charted_by_day():
    window, monthly = api_usage.window_for(90, TODAY)
    assert not monthly and window == api_usage.period_window(TODAY, 90)


def test_api_table_sorts_by_cost_and_shows_usage_only_for_one_unit(frame):
    table = api_usage.usage_table(frame, "API", api_usage.period_window(TODAY, 30))
    assert table["API"].tolist() == ["Places API", "BigQuery", "Vertex AI", "Geocoding API"]
    places_row, bq, _, geo = (table.iloc[i] for i in range(4))
    assert places_row["Usage"] == "3,000" and places_row["Cost (£)"] == pytest.approx(30.0)
    assert places_row["Price"] == "£15.00 per 1,000"               # cost over the 2,000 paid calls
    assert places_row["Free usage"] == "1,000"
    assert places_row["vs previous period"] == "▲ 25%"              # 24 -> 30
    assert bq["Usage"] == DASH and bq["Price"] == DASH                # TiB and GiB-months don't add up
    assert bq["vs previous period"] == "0%"                          # 4 -> 4
    assert geo["Price"] == "Free" and geo["Cost (£)"] == 0
    assert table["Share"].sum() == pytest.approx(100, abs=0.2)  # each share rounded to 0.1
    pa.Table.from_pandas(table)


def test_sku_table_has_api_and_sku_columns_and_prices_in_readable_units(frame):
    table = api_usage.usage_table(frame, "SKU", api_usage.period_window(TODAY, 30))
    assert list(table.columns[:2]) == ["API", "SKU"]
    analysis = table[table["SKU"] == "Analysis"].iloc[0]
    assert analysis["Usage"] == "0.5 TiB" and analysis["Price"] == "£6.00 per TiB"
    storage = table[table["SKU"] == "Active Logical Storage"].iloc[0]
    assert storage["Usage"] == "10.00 GiB-months" and storage["Price"] == "£0.100 per GiB-month"
    gemini = table[table["SKU"] == "Gemini Flash Lite Output"].iloc[0]
    assert gemini["Price"] == "£0.0022 per 1,000"
    assert gemini["vs previous period"] == "new"
    pa.Table.from_pandas(table)


def test_caller_and_project_tables(frame):
    window = api_usage.period_window(TODAY, 30)
    callers = api_usage.usage_table(frame, "Caller", window)
    assert callers["Caller"].iloc[0] == "…Ab12 (browser)"
    projects = api_usage.usage_table(frame, "Project", window)
    assert set(projects["Project"]) == {"jobsgopublic", "Site monitoring"}
    pa.Table.from_pandas(callers)
    pa.Table.from_pandas(projects)


def test_invoice_rounding_has_cost_but_no_usage_or_price():
    frame = api_usage.usage_frame(pd.DataFrame([
        row(date(2026, 11, 20), "Invoice", "Rounding Error", "count", 2, -0.004),
        places(date(2026, 11, 20), 100, 5.0)]))
    table = api_usage.usage_table(frame, "SKU", api_usage.period_window(TODAY, 30))
    rounding = table[table["API"] == "Invoice"].iloc[0]
    assert rounding["Usage"] == DASH and rounding["Price"] == DASH and rounding["Free usage"] == DASH
    assert rounding["Cost (£)"] == pytest.approx(0.0, abs=0.01)
    pa.Table.from_pandas(table)


def test_falling_cost_and_empty_period():
    frame = api_usage.usage_frame(pd.DataFrame([places(date(2026, 10, 15), 100, 10.0),
                                                places(date(2026, 11, 15), 100, 5.0)]))
    table = api_usage.usage_table(frame, "API", api_usage.period_window(TODAY, 30))
    assert table["vs previous period"].iloc[0] == "▼ 50%"
    empty = api_usage.usage_table(frame, "API", api_usage.period_window(date(2027, 6, 1), 7))
    assert empty.empty and "Cost (£)" in empty.columns
    pa.Table.from_pandas(empty)


def test_tiles_compare_month_to_date_with_the_same_point_last_month():
    frame = api_usage.usage_frame(pd.DataFrame([
        places(date(2026, 11, 1), 10, 10.0), places(date(2026, 11, 28), 10, 30.0),
        row(date(2026, 11, 5), "BigQuery", "Analysis", "tebibyte", 1, 10.0),
        places(date(2026, 10, 3), 10, 7.0), places(date(2026, 10, 30), 10, 100.0),
    ]))
    tiles = api_usage.tiles(frame, TODAY)
    assert tiles["month_to_date"] == pytest.approx(50.0)
    assert tiles["last_month_to_date"] == pytest.approx(7.0)         # 1-28 Oct only
    assert tiles["last_month"] == pytest.approx(107.0)
    assert tiles["top_api"] == "Places API" and tiles["top_share"] == pytest.approx(0.8)


def test_same_point_is_capped_at_the_end_of_a_short_month():
    frame = api_usage.usage_frame(pd.DataFrame([places(date(2027, 2, 28), 10, 5.0)]))
    assert api_usage.tiles(frame, date(2027, 3, 31))["last_month_to_date"] == pytest.approx(5.0)


def test_tiles_with_nothing_this_month():
    frame = api_usage.usage_frame(pd.DataFrame([places(date(2026, 10, 3), 10, 7.0)]))
    tiles = api_usage.tiles(frame, TODAY)
    assert tiles["month_to_date"] == 0 and tiles["top_api"] is None


def test_chart_data_keeps_the_biggest_groups_and_buckets_months(frame):
    window = api_usage.period_window(TODAY, 30)
    data, order = api_usage.chart_data(frame, "SKU", window, monthly=False, top_n=2)
    assert order == ["Places API · Place Details", "BigQuery · Analysis", api_usage.EVERYTHING_ELSE]
    assert data["cost"].sum() == pytest.approx(34.02)
    monthly, _ = api_usage.chart_data(frame, "API", api_usage.months_window(TODAY, 12), monthly=True)
    assert set(pd.to_datetime(monthly["period"]).dt.day) == {1}
    assert monthly["cost"].sum() == pytest.approx(62.02)


def test_freshness_per_account():
    rows = usage_rows()
    rows.loc[rows["account"] == "JGP account", "last_export"] = datetime(2026, 11, 25, 12, tzinfo=UTC)
    fresh = api_usage.freshness(api_usage.usage_frame(rows), datetime(2026, 11, 28, 12, tzinfo=UTC))
    assert fresh == [  # alphabetical by account
        {"account": "JGP account", "currency": "GBP", "last_export": pd.Timestamp(datetime(2026, 11, 25, 12, tzinfo=UTC)),
         "hours": 72.0, "state": "red"},
        {"account": "Jobiqo account", "currency": "EUR", "last_export": pd.Timestamp(datetime(2026, 11, 28, 3, tzinfo=UTC)),
         "hours": 9.0, "state": "green"},
    ]


def test_estimated_rates_in_window():
    rows = usage_rows()
    frame = api_usage.usage_frame(rows)
    assert not api_usage.has_estimated_rates(frame, api_usage.period_window(TODAY, 30))
    rows.loc[0, "rate_estimated"] = True
    assert api_usage.has_estimated_rates(api_usage.usage_frame(rows), api_usage.period_window(TODAY, 30))


@pytest.mark.parametrize("value, text", [(1234.5, "£1,234.50"), (0.1, "£0.100"), (0.0022, "£0.0022"), (0.000012, "£0.000012")])
def test_money(value, text):
    assert api_usage.money(value) == text


def test_view_dtypes_from_bigquery_are_handled():
    """BigQuery returns day as dbdate and rate_estimated as nullable boolean."""
    rows = usage_rows()
    rows["day"] = pd.Series(rows["day"].astype(str)).astype("string")
    rows["rate_estimated"] = rows["rate_estimated"].astype("boolean")
    rows.loc[0, "rate_estimated"] = pd.NA
    frame = api_usage.usage_frame(rows)
    assert frame["day"].dtype == "datetime64[ns]"
    assert not api_usage.has_estimated_rates(frame, api_usage.period_window(TODAY, 30))
    assert timedelta(days=1) == api_usage.period_window(TODAY, 1).end - api_usage.period_window(TODAY, 1).prev_end


@pytest.mark.parametrize("units, unit, text", [(3.29e-06, "gibibyte", "<0.001 GiB"), (0.5, "tebibyte", "0.5 TiB"),
                                               (0, "count", "0"), (56431, "count", "56,431")])
def test_usage_text_never_uses_scientific_notation(units, unit, text):
    assert api_usage._usage_text(units, unit) == text


# --------------------------------------------------------------------------- list prices and allowances

def tier_rows(sku_id, unit, tiers, level="ACCOUNT", interval="MONTHLY"):
    service, sku = sku_id.split("|")
    return [dict(sku_id=sku_id, service=service, sku=sku, unit=unit, aggregation_level=level,
                 aggregation_interval=interval, tier_index=i, tier_start=start, per_quantity=qty, price_gbp=price)
            for i, (start, qty, price) in enumerate(tiers)]


@pytest.fixture
def prices():
    return api_usage.price_lists(pd.DataFrame(
        tier_rows("Places API|Place Details", "count", [(0, 1000, 0), (5000, 1000, 12.7789), (100000, 1000, 10.22312)])
        + tier_rows("Geocoding API|Geocoding", "count", [(0, 1000, 0), (10000, 1000, 3.7585)])
        + tier_rows("BigQuery|Analysis", "tebibyte", [(0, 1, 0), (1, 1, 4.698125)])
        + tier_rows("Vertex AI|Gemini Flash Lite Output", "count", [(0, 1e6, 1.87925)])
        + tier_rows("Cloud Logging|Log Storage cost", "gibibyte", [(0, 1, 0), (50, 1, 0.37585)], level="PROJECT")
        + tier_rows("Places API|Basic Data", "count", [(0, 1, 0)])
        + tier_rows("BigQuery|Streaming Insert", "mebibyte", [(0, 200, 0.007517)])
        + tier_rows("BigQuery|Active Logical Storage", "gibibyte month", [(0, 1, 0), (10, 1, 0.015034)])))


@pytest.mark.parametrize("sku_id, used, text", [
    ("Places API|Place Details", None, "5,000 free a month, then £12.78 per 1,000; £10.22 per 1,000 from 100,000"),
    ("Places API|Place Details", 57178,
     "5,000 free a month, then £12.78 per 1,000; £10.22 per 1,000 from 100,000 (this month 57,178 of 100,000)"),
    ("Places API|Place Details", 30000, "5,000 free a month, then £12.78 per 1,000; £10.22 per 1,000 from 100,000"),
    ("Places API|Place Details", 3000, "5,000 free a month, then £12.78 per 1,000; £10.22 per 1,000 from 100,000"),
    ("BigQuery|Analysis", 1.54, "1 TiB free a month, then £4.70 per TiB"),
    ("Vertex AI|Gemini Flash Lite Output", None, "£1.88 per 1M"),
    ("Cloud Logging|Log Storage cost", None, "50 GiB free a month per project, then £0.376 per GiB"),
    ("Places API|Basic Data", None, "Free"),
    ("BigQuery|Streaming Insert", None, "£0.0075 per 200 MiB"),
    ("BigQuery|Active Logical Storage", None, "10 GiB free a month, then £0.015 per GiB-month"),
])
def test_list_price_text(prices, sku_id, used, text):
    assert api_usage.list_price_text(prices[sku_id], used) == text


def test_free_allowance(prices):
    assert api_usage.free_allowance(prices["Places API|Place Details"]) == 5000
    assert api_usage.free_allowance(prices["Vertex AI|Gemini Flash Lite Output"]) is None   # never free
    assert api_usage.free_allowance(prices["Places API|Basic Data"]) is None                # always free


def test_allowance_table_statuses_per_account_and_per_project(prices):
    frame = api_usage.usage_frame(pd.DataFrame([
        places(date(2026, 11, 1), 3000, 0.0), places(date(2026, 11, 2), 3000, 12.0),     # used up on 2 Nov
        places(date(2026, 10, 30), 99000, 1000.0),                                       # last month: ignored
        row(date(2026, 11, 3), "Geocoding API", "Geocoding", "count", 8500, 0.0),        # 85%
        row(date(2026, 11, 4), "Geocoding API", "Geocoding", "count", 100, 0.0, account="JGP account",
            currency="GBP", project="Site monitoring"),                                  # same SKU, other account
        row(date(2026, 11, 5), "Cloud Logging", "Log Storage cost", "gibibyte", 30, 0.0, account="JGP account",
            currency="GBP", project="Site monitoring"),
        row(date(2026, 11, 5), "Cloud Logging", "Log Storage cost", "gibibyte", 10, 0.0, account="JGP account",
            currency="GBP", project="Profile Matching"),
        row(date(2026, 11, 6), "Vertex AI", "Gemini Flash Lite Output", "count", 9000, 0.02),  # no allowance
    ]))
    table = api_usage.allowance_table(frame, prices, date(2026, 11, 1), TODAY)
    assert table[["Account", "SKU", "Free allowance", "Used this month", "Status"]].values.tolist() == [
        ["Jobiqo account", "Place Details", "5,000 a month", "6,000", "🔴 Used up on 2 Nov"],
        ["Jobiqo account", "Geocoding", "10,000 a month", "8,500", "🟠 85% used"],
        ["JGP account · Site monitoring", "Log Storage cost", "50 GiB a month", "30 GiB", "🟢 60% used"],
        ["JGP account · Profile Matching", "Log Storage cost", "50 GiB a month", "10 GiB", "🟢 20% used"],
        ["JGP account", "Geocoding", "10,000 a month", "100", "🟢 1% used"],
    ]
    pa.Table.from_pandas(table)


def test_allowance_table_empty_month(prices):
    frame = api_usage.usage_frame(pd.DataFrame([places(date(2026, 10, 3), 10, 0.0)]))
    table = api_usage.allowance_table(frame, prices, date(2026, 11, 1), TODAY)
    assert table.empty and list(table.columns) == api_usage.ALLOWANCE_COLUMNS
    pa.Table.from_pandas(table)


def test_sku_table_gets_a_list_price_only_when_split_by_sku(frame, prices):
    window = api_usage.period_window(TODAY, 30)
    table = api_usage.usage_table(frame, "SKU", window, prices, {"Places API|Place Details": 60000})
    by_sku = dict(zip(table["SKU"], table["List price"]))
    assert by_sku["Place Details"].endswith("(this month 60,000 of 100,000)")
    assert by_sku["Geocoding"] == "10,000 free a month, then £3.76 per 1,000"
    assert by_sku["Active Logical Storage"] == "10 GiB free a month, then £0.015 per GiB-month"
    assert by_sku["Analysis"] == "1 TiB free a month, then £4.70 per TiB"
    gemini = table[table["SKU"] == "Gemini Flash Lite Output"].iloc[0]
    assert gemini["Price"] == "£2.22 per 1M" and gemini["List price"] == "£1.88 per 1M"   # same terms
    assert list(table.columns) == ["API", "SKU", "Usage", "Cost (£)", "Price", "List price", "Free usage", "Share",
                                   "vs previous period"]
    assert "List price" not in api_usage.usage_table(frame, "API", window, prices).columns
    pa.Table.from_pandas(table)


def test_month_usage_takes_the_busiest_account(prices):
    frame = api_usage.usage_frame(pd.DataFrame([
        row(date(2026, 11, 3), "Geocoding API", "Geocoding", "count", 8500, 0.0),
        row(date(2026, 11, 4), "Geocoding API", "Geocoding", "count", 100, 0.0, account="JGP account", currency="GBP"),
    ]))
    assert api_usage.month_usage(frame, prices, date(2026, 11, 1), TODAY) == {"Geocoding API|Geocoding": 8500.0}


def test_sku_missing_from_the_price_list_shows_a_dash(frame, prices):
    del prices["Geocoding API|Geocoding"]
    table = api_usage.usage_table(frame, "SKU", api_usage.period_window(TODAY, 30), prices)
    assert table.loc[table["SKU"] == "Geocoding", "List price"].iloc[0] == DASH



# --------------------------------------------------------------------------- calendar months

def test_period_options_list_every_month_with_data_newest_first():
    options = api_usage.period_options(date(2025, 4, 16), date(2026, 12, 1))
    labels = list(options)
    assert labels[:4] == list(api_usage.PERIODS)
    assert labels[4] == "This month (December 2026)" and options[labels[4]] == date(2026, 12, 1)
    assert labels[5] == "November 2026" and options["November 2026"] == date(2026, 11, 1)
    assert labels[-1] == "April 2025" and len(labels) == 4 + 21


@pytest.mark.parametrize("month, today, window", [
    (date(2026, 11, 1), date(2026, 12, 1), (date(2026, 11, 1), date(2026, 11, 30), date(2026, 10, 1), date(2026, 10, 31))),
    (date(2026, 12, 1), date(2026, 12, 1), (date(2026, 12, 1), date(2026, 12, 1), date(2026, 11, 1), date(2026, 11, 30))),
    (date(2027, 3, 1), date(2027, 6, 1), (date(2027, 3, 1), date(2027, 3, 31), date(2027, 2, 1), date(2027, 2, 28))),
    (date(2027, 1, 1), date(2027, 6, 1), (date(2027, 1, 1), date(2027, 1, 31), date(2026, 12, 1), date(2026, 12, 31))),
])
def test_a_calendar_month_compares_with_the_whole_month_before(month, today, window):
    w, monthly = api_usage.window_for(month, today)
    assert not monthly and (w.start, w.end, w.prev_start, w.prev_end) == window


def test_allowance_month_follows_a_chosen_month_else_this_month():
    today = date(2026, 12, 1)
    assert api_usage.allowance_month(30, today) == (date(2026, 12, 1), today)
    assert api_usage.allowance_month(None, today) == (date(2026, 12, 1), today)
    assert api_usage.allowance_month(date(2026, 11, 1), today) == (date(2026, 11, 1), date(2026, 11, 30))


def test_allowances_for_a_past_month_ignore_other_months(prices):
    frame = api_usage.usage_frame(pd.DataFrame([
        places(date(2026, 11, 2), 6000, 12.0),          # November: used up on 2 Nov
        places(date(2026, 12, 1), 41, 0.0),             # December: 1%
    ]))
    november = api_usage.allowance_table(frame, prices, date(2026, 11, 1), date(2026, 11, 30))
    assert november[["Status", "Used this month"]].values.tolist() == [["🔴 Used up on 2 Nov", "6,000"]]
    december = api_usage.allowance_table(frame, prices, date(2026, 12, 1), date(2026, 12, 1))
    assert december[["Status", "Used this month"]].values.tolist() == [["🟢 1% used", "41"]]


def test_sku_table_for_a_past_month_names_the_month_in_the_tier_note(prices):
    frame = api_usage.usage_frame(pd.DataFrame([places(date(2026, 11, 10), 57000, 666.0),
                                                places(date(2026, 10, 10), 50000, 575.0)]))
    window, _ = api_usage.window_for(date(2026, 11, 1), date(2026, 12, 1))
    used = api_usage.month_usage(frame, prices, window.start, window.end)
    table = api_usage.usage_table(frame, "SKU", window, prices, used, "in November")
    row = table.iloc[0]
    assert row["List price"].endswith("(in November 57,000 of 100,000)")
    assert row["vs previous period"] == "▲ 16%"                      # 575 -> 666, the month before
