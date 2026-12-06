"""Headless tests for the CV parsing tab's logic (dashboard/cv_parsing.py). Log rows mimic
billing_data.cv_parsing_log, with made-up ids; billing rows mimic billing_data.v_api_usage; Google's
calls mimic vertex.calls_frame. Every table is also serialised with pyarrow, the path st.dataframe takes."""
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pyarrow as pa
import pytest

from dashboard import cv_parsing as cv
from dashboard import vertex

UTC = timezone.utc
LITE = "gemini-3.5-flash-lite"
IN_SKU = "Gemini 3.5 Flash Lite Global Text Input - Predictions"
OUT_SKU = "Gemini 3.5 Flash Lite Global Text Output - Predictions"


def fake_cv(n: int) -> str:
    return f"{n:02x}" * 32  # a made-up 64-hex id, like a SHA-256, distinct in its first 10 characters


A, B, C, D, E, F = (fake_cv(n) for n in (0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6))


def call(cv_id, when, prompt, answer, thinking, finish="STOP", model=LITE, delay_s=10):
    at = pd.Timestamp(when, tz="UTC")
    return dict(request_id=f"req-{cv_id[-4:]}-{at:%H%M}", cv_id=cv_id, event_id=f"ev-{at:%d%H%M}",
                model_version=model, response_id=f"Ab12{at:%H%M}", prompt_token_count=prompt,
                candidates_token_count=answer, thoughts_token_count=thinking,
                total_token_count=prompt + answer + thinking, finish_reason=finish, server_timing=None,
                server_duration_ms=None, response_date=at, ingested_at=at + timedelta(seconds=delay_s))


def log_rows() -> pd.DataFrame:
    return pd.DataFrame([
        call(E, "2026-12-04 18:00", 2800, 1200, 2500),                      # parsed, day before
        call(A, "2026-12-05 10:00", 3000, 1500, 3000),                      # parsed
        call(A, "2026-12-05 10:05", 3000, 1400, 2600, delay_s=12),          # the same CV again
        call(B, "2026-12-05 11:00", 3800, 5, 400),                          # blank answer
        call(B, "2026-12-05 11:02", 3800, 5, 420),                          # blank again
        call(cv.EMPTY_CV, "2026-12-05 12:00", 2016, 5, 350),                # empty file
        call(C, "2026-12-05 13:00", 3100, 9, 450),                          # blank, then...
        call(C, "2026-12-05 13:03", 3100, 1400, 3000),                      # ...parsed
        call(D, "2026-12-05 14:00", 2900, 8000, 100, finish="MAX_TOKENS"),  # cut off
        call(F, "2026-12-05 15:00", 2700, 1300, 2000, model="gemini-9-unbilled"),  # no price
    ])


def billing_row(day, sku, units, cost, project=cv.PROJECT, export=datetime(2026, 12, 6, 6, tzinfo=UTC)):
    return dict(day=day, project_id=project, service="Vertex AI", sku=sku, units=units, cost_gbp=cost,
                last_export=export)


@pytest.fixture
def billing() -> pd.DataFrame:
    """£0.20 per 1M input tokens, £2.00 per 1M output, for flash lite in the CV project."""
    return pd.DataFrame([billing_row(date(2026, 12, 4), IN_SKU, 1_000_000, 0.20),
                         billing_row(date(2026, 12, 4), OUT_SKU, 1_000_000, 2.00),
                         billing_row(date(2026, 12, 5), IN_SKU, 25_000, 0.005),
                         billing_row(date(2026, 12, 5), OUT_SKU, 30_000, 0.06)])


@pytest.fixture
def calls(billing) -> pd.DataFrame:
    return cv.prepare(log_rows(), vertex.token_prices(billing))


def google_calls() -> pd.DataFrame:
    """Google's count: one call per log row, plus one refused call and one in another project."""
    rows = [dict(time=r.response_date.floor("min"), project_id=cv.PROJECT, Project="CV parsing", Model=r.model_version,
                 Method="GenerateContent", Result=vertex.OK, calls=1.0) for r in log_rows().itertuples()]
    rows.append(dict(time=pd.Timestamp("2026-12-05 16:00", tz="UTC"), project_id=cv.PROJECT, Project="CV parsing",
                     Model=LITE, Method="GenerateContent", Result="Rate-limited (429)", calls=1.0))
    rows.append(dict(time=pd.Timestamp("2026-12-05 16:00", tz="UTC"), project_id="jgp-profile-matching",
                     Project="Profile Matching", Model="gemini-embedding-2", Method="EmbedContent",
                     Result=vertex.OK, calls=500.0))
    return pd.DataFrame(rows)


def arrow_ok(frame: pd.DataFrame) -> None:
    pa.Table.from_pandas(frame)


# --------------------------------------------------------------------------- calls

def test_empty_cv_is_the_sha256_of_nothing():
    assert cv.EMPTY_CV == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_prepare_prices_input_thinking_and_answer(calls):
    first_a = calls[calls["cv_id"] == A].iloc[0]
    assert first_a["cost_input"] == pytest.approx(3000 * 0.20e-6)
    assert first_a["cost_thinking"] == pytest.approx(3000 * 2e-6)  # thinking is billed as output
    assert first_a["cost_answer"] == pytest.approx(1500 * 2e-6)
    assert first_a["cost"] == pytest.approx(0.0006 + 0.006 + 0.003)
    assert calls.loc[calls["cv_id"] == F, "cost"].isna().all()  # a model Google never billed


def test_prepare_numbers_sends_across_the_whole_log(calls):
    a = calls[calls["cv_id"] == A]
    assert list(a["send"]) == [1, 2] and list(a["Send"]) == [cv.NEW, cv.REPEAT]
    assert calls["response_date"].is_monotonic_increasing


def test_prepare_flags_each_way_a_parse_fails(calls):
    by_cv = calls.groupby("cv_id")
    assert by_cv["empty_file"].all()[cv.EMPTY_CV] and not by_cv["blank_answer"].any()[cv.EMPTY_CV]
    assert by_cv["blank_answer"].all()[B] and not by_cv["stopped"].any()[B]  # STOP, yet blank
    assert by_cv["stopped"].all()[D]
    assert list(calls.loc[calls["cv_id"] == C, "parsed"]) == [False, True]


def test_prepare_treats_missing_counts_and_reasons_as_nothing():
    row = call(A, "2026-12-05 10:00", 3000, 1500, 0)
    row.update(thoughts_token_count=None, finish_reason=None)
    out = cv.prepare(pd.DataFrame([row]).astype({"thoughts_token_count": "Int64"}), {})
    assert out.loc[0, "thoughts_token_count"] == 0
    assert out.loc[0, "finish_reason"] == cv.NO_REASON and out.loc[0, "stopped"]


def test_window_start_never_goes_before_logging_began():
    assert cv.window_start("Since logging started (4 Dec)", datetime(2026, 12, 20, tzinfo=UTC)) == cv.LIVE_FROM
    assert cv.window_start("Last 24 hours", datetime(2026, 12, 5, 12, tzinfo=UTC)) == cv.LIVE_FROM
    assert cv.window_start("Last 24 hours", datetime(2026, 12, 6, 12, tzinfo=UTC)) == pd.Timestamp("2026-12-05 12:00", tz="UTC")


def test_within_filters_period_and_model(calls):
    assert set(cv.within(calls, pd.Timestamp("2026-12-05", tz="UTC"))["cv_id"]) == {A, B, C, D, F, cv.EMPTY_CV}
    assert set(cv.within(calls, cv.LIVE_FROM, ["gemini-9-unbilled"])["cv_id"]) == {F}


def test_tiles_count_cvs_not_calls(calls):
    t = cv.tiles(calls)
    assert (t["sent"], t["parsed"], t["calls"], t["repeats"]) == (7, 4, 10, 3)  # A, B, C each sent twice
    assert t["not_parsed"] == {cv.BLANK: 1, cv.EMPTY_FILE: 1, cv.STOPPED: 1}
    assert t["cost_per_cv"] == pytest.approx(t["cost"] / 4)
    assert cv.not_parsed_text(t["not_parsed"]) == "1 blank · 1 empty file · 1 stopped"
    assert cv.not_parsed_text({cv.BLANK: 0, cv.EMPTY_FILE: 2, cv.STOPPED: 0}) == "2 empty file"
    assert cv.not_parsed_text({cv.BLANK: 0, cv.EMPTY_FILE: 0, cv.STOPPED: 0}) is None


def test_repeat_split_tells_a_resend_after_a_good_parse_from_one_after_a_failure(calls):
    # A was parsed, then sent again; B and C came back blank, then were sent again
    assert cv.repeat_split(calls) == {"repeats": 3, "after_parse": 1, "after_failure": 2}
    # the earlier send can fall before the period and still decides it
    assert cv.repeat_split(cv.within(calls, pd.Timestamp("2026-12-05 10:01", tz="UTC"))) == \
        {"repeats": 3, "after_parse": 1, "after_failure": 2}


def test_repeats_text_states_the_split():
    text = cv.repeats_text({"repeats": 20, "after_parse": 16, "after_failure": 4})
    assert "16 came after a parse that worked" in text and "4 after one that failed" in text
    assert "1 repeat send," in cv.repeats_text({"repeats": 1, "after_parse": 1, "after_failure": 0})
    assert "No repeat sends in this period" in cv.repeats_text({"repeats": 0, "after_parse": 0, "after_failure": 0})


def test_a_cv_parsed_in_the_end_is_parsed(calls):
    assert C not in cv.not_parsed_reasons(calls).index


def test_empty_file_beats_other_reasons():
    rows = pd.DataFrame([call(cv.EMPTY_CV, "2026-12-05 12:00", 2016, 0, 0, finish="SAFETY")])
    assert cv.not_parsed_reasons(cv.prepare(rows, {})).to_dict() == {cv.EMPTY_CV: cv.EMPTY_FILE}


def test_log_check_against_googles_count(calls):
    check = cv.log_check(calls, google_calls(), cv.LIVE_FROM)
    assert check == {"google": 11, "failed": 1, "logged": 10, "delay_s": 10.0}  # other projects ignored
    assert cv.log_check(calls, google_calls(), cv.LIVE_FROM, [LITE])["google"] == 10


# --------------------------------------------------------------------------- charts

def test_over_time_splits_new_and_repeat_per_uk_hour(calls):
    hours = cv.over_time(calls, "h")
    ten = hours[hours["time"] == pd.Timestamp("2026-12-05 10:00")]  # December: UK = UTC
    assert dict(zip(ten["Send"], ten["calls"])) == {cv.NEW: 1, cv.REPEAT: 1}
    days = cv.over_time(calls, "D")
    assert days.groupby("time")["calls"].sum().tolist() == [1, 9]
    arrow_ok(hours)


def test_funnel_uses_ga4_since_start_and_parsed_cvs():
    ga4 = pd.DataFrame([
        dict(board="Jobs Go Public", hour=pd.Timestamp("2026-12-04 16:00", tz="UTC"), import_views=50, personal_info=40, completed=30),
        dict(board="Jobs Go Public", hour=pd.Timestamp("2026-12-04 17:00", tz="UTC"), import_views=10, personal_info=8, completed=7),
        dict(board="LG Jobs", hour=pd.Timestamp("2026-12-05 09:00", tz="UTC"), import_views=2, personal_info=2, completed=1)])
    steps, boards = cv.funnel(ga4, pd.Timestamp("2026-12-04 17:05", tz="UTC"), parsed=9)
    assert steps["Count"].tolist() == [12, 9, 10, 8]
    assert steps["Source"].tolist() == ["GA4", "Parse log", "GA4", "GA4"]
    assert boards.set_index("Board")["Import page"].to_dict() == {"Jobs Go Public": 10, "LG Jobs": 2}
    arrow_ok(steps), arrow_ok(boards)


def test_token_mix_shares_and_thinking_cost(calls):
    priced = calls[calls["cost"].notna()]
    mix, summary = cv.token_mix(priced)
    assert mix.groupby("Measure")["Share"].sum().tolist() == pytest.approx([1.0, 1.0])
    expected = priced["cost_thinking"].sum() / priced["cost"].sum()
    assert summary["thinking_cost_share"] == pytest.approx(expected)
    assert summary["input"] == pytest.approx(priced["prompt_token_count"].mean())
    arrow_ok(mix)


def test_daily_cost_labels_partial_days(calls):
    daily = cv.daily_cost(calls, cv.LIVE_FROM, datetime(2026, 12, 5, 20, tzinfo=UTC))
    assert daily["Day"].tolist() == ["Fri 04 Dec (from 17:00)", "Sat 05 Dec (so far)"]
    assert daily["cvs"].tolist() == [1, 6]
    later = cv.daily_cost(calls, pd.Timestamp("2026-12-04", tz="UTC"), datetime(2026, 12, 7, tzinfo=UTC))
    assert later["Day"].tolist() == ["Fri 04 Dec", "Sat 05 Dec"]
    arrow_ok(daily)


def test_bill_check_uses_whole_days_logged_and_billed(calls, billing):
    check = cv.bill_check(calls, billing, cv.LIVE_FROM)
    assert (check["first_day"], check["last_day"]) == (date(2026, 12, 5), date(2026, 12, 5))  # 4 Dec half logged
    assert check["billed"] == pytest.approx(0.005 + 0.06)
    on_5th = calls[(calls["response_date"] >= pd.Timestamp("2026-12-05", tz="UTC"))]
    assert check["estimated"] == pytest.approx(on_5th["cost"].sum())


def test_bill_check_waits_for_a_whole_billed_day(calls, billing):
    early = billing.assign(last_export=datetime(2026, 12, 5, 23, tzinfo=UTC))  # 5 Dec not finished
    assert cv.bill_check(calls, early, cv.LIVE_FROM) is None
    assert cv.bill_check(calls, billing.iloc[0:0], cv.LIVE_FROM) is None


def test_bill_check_follows_the_model_filter(calls, billing):
    assert cv.bill_check(calls, billing, cv.LIVE_FROM, ["gemini-9-unbilled"]) is None  # never billed


def test_run_rate_uses_successful_cv_calls_since_production(calls):
    now = datetime(2026, 12, 5, 23, tzinfo=UTC)
    rate = cv.run_rate(google_calls(), 0.01, now)
    days = (pd.Timestamp(now) - cv.PRODUCTION_FROM).total_seconds() / 86400
    assert rate["per_day"] == pytest.approx(10 / days)
    assert rate["per_month"] == pytest.approx(10 / days * 0.01 * 30)
    assert rate["since"] == pd.Timestamp("2026-12-01 11:00")
    assert cv.run_rate(google_calls(), None, now) is None


# --------------------------------------------------------------------------- tables

def test_finish_reasons_explain_each_reason(calls):
    table = cv.finish_reasons(calls).set_index("Finish reason")
    assert table.loc["STOP", "Calls"] == 9 and table.loc["MAX_TOKENS", "Calls"] == 1
    assert table.loc["MAX_TOKENS", "Meaning"].startswith("Cut off")
    odd = cv.prepare(pd.DataFrame([call(A, "2026-12-05 10:00", 1, 100, 1, finish="NEW_THING")]), {})
    assert cv.finish_reasons(odd).loc[0, "Meaning"] == "Not a reason Google documents"
    arrow_ok(cv.finish_reasons(calls))


def test_cv_table_one_row_per_cv_with_flags(calls):
    table = cv.cv_table(calls)
    assert len(table) == 7 and table["CV"].str.len().eq(10).all()
    flags = dict(zip(table["CV"], table["Needs a look"]))
    assert flags[B[:10]] == "Blank answer · Sent 2×"
    assert flags[C[:10]] == "Blank answer (1 of 2) · Sent 2×"
    assert flags[cv.EMPTY_CV[:10]] == "Empty file"
    assert flags[D[:10]] == "Stopped early (MAX_TOKENS)"
    assert flags[A[:10]] == "Sent 2×" and flags[E[:10]] == ""
    a = table[table["CV"] == A[:10]].iloc[0]
    assert (a["Sends"], a["Thinking tokens"], a["Answer tokens"]) == (2, 5600, 2900)
    assert table["Last parsed (UK)"].is_monotonic_decreasing
    arrow_ok(table)


def test_needs_a_look_lists_failed_parses_first(calls):
    flagged = cv.needs_a_look(cv.cv_table(calls))
    assert flagged["CV"].tolist() == [D[:10], cv.EMPTY_CV[:10], B[:10], C[:10], A[:10]]
    assert not flagged["Parsed"].iloc[:3].any() and flagged["Parsed"].iloc[3:].all()
    arrow_ok(flagged)
