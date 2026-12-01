"""Headless tests for the Vertex AI tab's logic (dashboard/vertex.py). Series mimic the Cloud
Monitoring API's timeSeries JSON; billing rows mimic billing_data.v_api_usage. Every table is also
serialised with pyarrow, the path st.dataframe takes."""
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pyarrow as pa
import pytest

from dashboard import vertex

UTC = timezone.utc
CV = "site-monitoring-421401"
PM = "jgp-profile-matching"
LITE = "gemini-3.5-flash-lite"


def series(model, labels, points):
    """One Monitoring time series: points are (start time 'HH:MM' on 1 Dec 2026, value)."""
    return {"metric": {"type": "x", "labels": labels},
            "resource": {"type": "aiplatform.googleapis.com/PublisherModel",
                         "labels": {"model_user_id": model, "location": "global"}},
            "points": [{"interval": {"startTime": f"2026-12-01T{t}:16.001Z", "endTime": f"2026-12-01T{t}:59Z"},
                        "value": {"int64Value": str(v)}} for t, v in points]}


def call_series():
    return {
        CV: [series(LITE, {"method": "GenerateContent", "response_code": "200"}, [("11:03", 1), ("11:05", 2)])],
        PM: [series("gemini-embedding-2", {"method": "EmbedContent", "response_code": "200"}, [("11:03", 100)]),
             series("gemini-embedding-2", {"method": "EmbedContent", "response_code": "429"}, [("11:03", 5)]),
             series("text-embedding-005", {"method": "Predict", "response_code": "200"}, [("11:04", 1)])],
    }


def token_series():
    return {
        CV: [series(LITE, {"type": "input"}, [("11:03", 4000), ("11:05", 6000)]),
             series(LITE, {"type": "output"}, [("11:04", 10000), ("11:06", 20000)])],
        PM: [series("gemini-embedding-2", {"type": "input"}, [("11:03", 50000)]),
             series("text-embedding-005", {"type": "input"}, [("11:04", 10)])],
    }


def billing_row(day, project, sku, units, cost, export=datetime(2026, 12, 1, 6, tzinfo=UTC)):
    return dict(day=day, project_id=project, service="Vertex AI", sku=sku, units=units, cost_gbp=cost, last_export=export)


@pytest.fixture
def billing():
    return pd.DataFrame([
        billing_row(date(2026, 11, 30), CV, "Gemini 3.5 Flash Lite Global Text Input - Predictions", 1_000_000, 0.20),
        billing_row(date(2026, 11, 30), CV, "Gemini 3.5 Flash Lite Global Text Output - Predictions", 1_000_000, 2.00),
        billing_row(date(2026, 11, 30), CV, "Gemini 3.5 Flash Lite Global Text Input Caching", 5000, 0.001),
        billing_row(date(2026, 11, 29), PM, "Gemini MM Embedding - Batch Text Input", 2_000_000, 0.10),
        billing_row(date(2026, 11, 29), PM, "Gemini MM Embedding - Text Input", 1_000_000, 0.20),
        billing_row(date(2026, 11, 29), PM, "Embeddings for Text - Predictions", 100, 0.0),
    ])


@pytest.fixture
def data(billing):
    prices = vertex.token_prices(billing)
    return vertex.calls_frame(call_series()), vertex.priced(vertex.tokens_frame(token_series()), prices), prices


def arrow_ok(frame: pd.DataFrame) -> None:
    pa.Table.from_pandas(frame)


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status = body, status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self):
        return self.body


class FakeSession:
    def __init__(self, pages):
        self.pages, self.calls = list(pages), []

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        return self.pages.pop(0)


def test_fetch_series_follows_page_tokens():
    session = FakeSession([FakeResponse({"timeSeries": [1, 2], "nextPageToken": "p2"}),
                           FakeResponse({"timeSeries": [3]})])
    got = vertex.fetch_series(session, CV, vertex.CALLS_METRIC, datetime(2026, 12, 1, tzinfo=UTC))
    assert got == [1, 2, 3]
    assert CV in session.calls[0][0] and vertex.CALLS_METRIC in session.calls[0][1]["filter"]
    assert "pageToken" not in session.calls[0][1] and session.calls[1][1]["pageToken"] == "p2"


def test_fetch_series_raises_on_permission_error():
    with pytest.raises(RuntimeError, match="403"):
        vertex.fetch_series(FakeSession([FakeResponse({}, 403)]), CV, vertex.CALLS_METRIC, datetime.now(UTC))


def test_calls_frame_labels_projects_and_results():
    calls = vertex.calls_frame(call_series())
    assert calls["calls"].sum() == 109
    assert set(calls["Project"]) == {"CV parsing", "Profile Matching"}
    assert calls.loc[calls["Result"] == "Rate-limited (429)", "calls"].sum() == 5
    assert calls["time"].min() == pd.Timestamp("2026-12-01 11:03", tz="UTC")      # floored to the minute
    assert vertex.result_label("400") == "Error (400)" and vertex.result_label("") == "Unknown"


def test_frames_handle_no_data():
    assert vertex.calls_frame({}).empty
    empty = vertex.tokens_frame({CV: []})
    assert empty.empty and list(empty.columns) == ["time", "project_id", "Project", "Model", "input", "output"]


def test_tokens_frame_is_wide_per_minute():
    tokens = vertex.tokens_frame(token_series())
    cv = tokens[tokens["project_id"] == CV].set_index(tokens.loc[tokens["project_id"] == CV, "time"].dt.strftime("%H:%M"))
    assert cv.loc["11:03", "input"] == 4000 and cv.loc["11:03", "output"] == 0
    assert cv.loc["11:04", "output"] == 10000


@pytest.mark.parametrize("sku, expected", [
    ("Gemini 3.5 Flash Lite Global Text Output - Predictions", (LITE, "output")),
    (" Gemini 2.5 Flash GA Text Input - Predictions", ("gemini-2.5-flash", "input")),
    ("Gemini 3.8 Flash Regional Text Input - Predictions", ("gemini-3.8-flash", "input")),
    ("Gemini MM Embedding - Batch Text Input", ("gemini-embedding-2", "input")),
    ("Gemini 3.5 Flash Lite Global Text Input Caching", None),
    ("Embeddings for Text - Predictions", None),
])
def test_sku_model(sku, expected):
    assert vertex.sku_model(sku) == expected


def test_token_prices_blend_skus_and_fall_back_across_projects(billing):
    prices = vertex.token_prices(billing)
    assert prices[(CV, LITE, "input")] == pytest.approx(0.20 / 1e6)
    assert prices[(CV, LITE, "output")] == pytest.approx(2.00 / 1e6)
    assert prices[(PM, "gemini-embedding-2", "input")] == pytest.approx(0.30 / 3e6)   # batch + online blended
    assert prices[("*", LITE, "output")] == pytest.approx(2.00 / 1e6)
    assert vertex.token_prices(billing.iloc[0:0]) == {}


def test_priced_costs_tokens_and_leaves_unbilled_models_blank(data):
    _, tokens, _ = data
    cv = tokens[tokens["project_id"] == CV]
    assert cv["cost"].sum() == pytest.approx(10000 * 0.2e-6 + 30000 * 2e-6)
    assert vertex.unpriced_models(tokens) == ["text-embedding-005"]


def test_tiles_divide_by_successful_calls(data):
    calls, tokens, _ = data
    cv_calls, cv_tokens = calls[calls["project_id"] == CV], tokens[tokens["project_id"] == CV]
    tile = vertex.tiles(cv_calls, cv_tokens)
    assert tile["calls"] == 3 and tile["failed"] == 0
    assert tile["cost_per_call"] == pytest.approx(cv_tokens["cost"].sum() / 3)
    assert tile["input_per_call"] == pytest.approx(10000 / 3) and tile["output_per_call"] == pytest.approx(10000)
    assert vertex.tiles(calls, tokens)["failed"] == 5
    none = vertex.tiles(calls.iloc[0:0], tokens.iloc[0:0])
    assert none["calls"] == 0 and none["cost_per_call"] is None


def test_window_start_and_within(data):
    calls, _, _ = data
    now = datetime(2026, 12, 1, 11, 4, 30, tzinfo=UTC)
    assert vertex.window_start("All", now, datetime(2026, 8, 1, tzinfo=UTC)) == datetime(2026, 8, 1, tzinfo=UTC)
    start = vertex.window_start("Last 24 hours", now, None)
    assert start == datetime(2026, 11, 30, 11, 4, 30, tzinfo=UTC)
    assert len(vertex.within(calls, datetime(2026, 12, 1, 11, 4, tzinfo=UTC))) == 2   # 11:04 and 11:05 rows


def test_chart_frames_bucket_in_uk_time(data):
    calls, tokens, _ = data
    cost, results = vertex.chart_frames(calls, tokens, "h")
    assert cost["time"].dt.hour.unique().tolist() == [11]                      # 1 Dec is GMT: UK = UTC
    cv = cost[cost["Project"] == "CV parsing"].iloc[0]
    assert cv["calls"] == 3 and cv["cost_per_call"] == pytest.approx(cv["cost"] / 3)
    assert results.groupby("Result")["calls"].sum().to_dict() == {"OK": 104, "Rate-limited (429)": 5}
    summer = calls.assign(time=calls["time"] - timedelta(days=150))         # 4 Jul: BST
    summer_cost, _ = vertex.chart_frames(summer, tokens.iloc[0:0], "h")
    assert summer_cost["time"].dt.hour.unique().tolist() == [12]
    arrow_ok(cost), arrow_ok(results)


def test_model_table(data):
    calls, tokens, prices = data
    table = vertex.model_table(calls, tokens, prices)
    assert table.iloc[0]["Model"] == LITE                                        # most expensive first
    embed = table[table["Model"] == "gemini-embedding-2"].iloc[0]
    assert embed["Calls"] == 105 and embed["Failed"] == 5 and embed["£ per 1M input"] == "£0.1000" and embed["£ per 1M output"] == "—"
    unbilled = table[table["Model"] == "text-embedding-005"].iloc[0]
    assert pd.isna(unbilled["Est. cost (£)"]) and table.index[-1] == unbilled.name   # no price: last
    arrow_ok(table)


def test_call_log_one_row_per_minute_newest_first(data):
    calls, tokens, _ = data
    log = vertex.call_log(calls, tokens)
    cv = log[log["Project"] == "CV parsing"]
    assert cv["Time (UK)"].dt.strftime("%H:%M").tolist() == ["11:06", "11:05", "11:04", "11:03"]
    answer_only = cv.iloc[0]                                                     # output counted a minute later
    assert answer_only["Calls"] == 0 and answer_only["Result"] == "—" and answer_only["Output tokens"] == 20000
    mixed = log[(log["Model"] == "gemini-embedding-2")].iloc[0]
    assert mixed["Result"] == "OK 100, Rate-limited (429) 5" and mixed["Calls"] == 105
    arrow_ok(log)


def test_reconcile_compares_whole_billed_days(billing):
    tokens = vertex.priced(vertex.tokens_frame({CV: [
        series(LITE, {"type": "input"}, [("10:00", 1)])]}), vertex.token_prices(billing))
    day = tokens.assign(time=pd.Timestamp("2026-11-30 10:00", tz="UTC"), input=1_000_000.0, output=1_000_000.0)
    day = vertex.priced(day.drop(columns="cost"), vertex.token_prices(billing))
    earlier = day.assign(time=pd.Timestamp("2026-08-27 10:00", tz="UTC"))       # before any bill
    both = pd.concat([day, earlier], ignore_index=True)
    check = vertex.reconcile(both, billing, [CV], None)
    assert check["first_day"] == date(2026, 11, 30) and check["last_day"] == date(2026, 11, 30)
    assert check["billed"] == pytest.approx(2.201) and check["estimated"] == pytest.approx(2.20)
    assert vertex.reconcile(both, billing, [CV], datetime(2026, 12, 1, 9, tzinfo=UTC)) is None   # not billed yet
    assert vertex.reconcile(both, billing, ["other"], None) is None


def test_reconcile_can_narrow_to_models(billing):
    prices = vertex.token_prices(billing)
    day = pd.DataFrame([
        {"time": pd.Timestamp("2026-11-29 10:00", tz="UTC"), "project_id": PM, "Project": "Profile Matching",
         "Model": "gemini-embedding-2", "input": 3_000_000.0, "output": 0.0},
        {"time": pd.Timestamp("2026-11-30 10:00", tz="UTC"), "project_id": CV, "Project": "CV parsing",
         "Model": LITE, "input": 1_000_000.0, "output": 1_000_000.0}])
    tokens = vertex.priced(day, prices)
    embed = vertex.reconcile(tokens, billing, [CV, PM], None, ["gemini-embedding-2"])
    assert embed["billed"] == pytest.approx(0.30) and embed["estimated"] == pytest.approx(0.30)
    everything = vertex.reconcile(tokens, billing, [CV, PM], None)
    assert everything["billed"] == pytest.approx(2.501) and everything["estimated"] == pytest.approx(2.50)


def test_reconcile_runs_to_the_projects_latest_export(billing):
    """No Vertex calls on the last days still counts as billed: the export got there for other services."""
    later = pd.concat([billing, pd.DataFrame([dict(day=date(2026, 12, 5), project_id=CV, service="BigQuery", sku="Analysis",
                                                   units=1, cost_gbp=0.0, last_export=datetime(2026, 12, 6, 3, tzinfo=UTC))])])
    tokens = vertex.priced(vertex.tokens_frame(token_series()), vertex.token_prices(billing))   # calls on 1 Dec
    check = vertex.reconcile(tokens, later, [CV], None)
    assert check["last_day"] == date(2026, 12, 5) and check["billed"] == pytest.approx(2.201)
    assert check["estimated"] == pytest.approx(tokens.loc[tokens["project_id"] == CV, "cost"].sum())   # 1 Dec only
