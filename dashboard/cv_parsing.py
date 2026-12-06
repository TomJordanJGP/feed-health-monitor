"""Display logic for the CV parsing tab: one row per CV, from the log the CV parsing API writes.

`billing_data.cv_parsing_log` holds one row per Gemini call made while parsing a CV, with Gemini's
own token counts and finish reason. `cv_id` is a SHA-256 of the CV, so a CV sent twice keeps its
cv_id. That makes the CV, not the call, the unit here: was it parsed, how often was it sent, what
did it cost.

A call can come back without a usable parse in three ways, and Gemini's finish reason only catches
one of them:
- **Stopped:** the finish reason isn't STOP (cut off at the token limit, blocked...).
- **Empty file:** the board sent a CV with no content (its SHA-256 is the hash of nothing).
- **Blank answer:** the CV has content, but Gemini answered with next to nothing. The finish reason
  still says STOP; only the size of the answer gives it away.

Cloud Monitoring's call count (the Vertex AI tab's data) is the check that the log is complete, and
the cost uses the price Google actually billed (vertex.token_prices), so both tabs agree.

Pure pandas, no Streamlit import, so it is tested headless (tests/test_cv_parsing.py).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta

import pandas as pd

from dashboard import vertex

PROJECT = "site-monitoring-421401"  # where the CV parsing API calls Gemini (vertex.PROJECTS)
LIVE_FROM = pd.Timestamp("2026-12-04 17:00", tz="UTC")  # first logged call 17:05 UTC; an earlier row is a test
PRODUCTION_FROM = pd.Timestamp("2026-12-01 11:00", tz="UTC")  # continuous CV parsing traffic began
EMPTY_CV = hashlib.sha256(b"").hexdigest()  # the cv_id of a CV with no content
BLANK_ANSWER = 50  # answer tokens: a parsed CV gets hundreds; an empty file or a refusal gets 5-9

PERIODS = {"Since logging started (4 Dec)": None, "Last 24 hours": timedelta(hours=24),
           "Last 7 days": timedelta(days=7), "Last 30 days": timedelta(days=30)}
NEW, REPEAT = "New CV", "Repeat send"
EMPTY_FILE, STOPPED, BLANK = "Empty file", "Stopped early", "Blank answer"
PARTS = ["Input (instructions + CV)", "Thinking", "Answer"]
NO_REASON = "(none)"
FINISH_MEANINGS = {
    "STOP": "Finished normally (not proof of a parse: blank answers finish with STOP too)",
    "MAX_TOKENS": "Cut off at the token limit: the parse is incomplete",
    "SAFETY": "Blocked by Google's safety filter",
    "RECITATION": "Blocked as copied text",
    "PROHIBITED_CONTENT": "Blocked: prohibited content",
    "SPII": "Blocked: sensitive personal data",
    "BLOCKLIST": "Blocked: a blocked term",
    "MALFORMED_FUNCTION_CALL": "Gemini returned an invalid structured answer",
    "OTHER": "Stopped for another reason",
    NO_REASON: "No finish reason recorded",
}
TOKENS = ["prompt_token_count", "candidates_token_count", "thoughts_token_count", "total_token_count"]


def window_start(period: str, now: datetime) -> pd.Timestamp:
    """Start of the period, never before logging began."""
    back = PERIODS[period]
    return LIVE_FROM if back is None else max(LIVE_FROM, pd.Timestamp(now) - back)


def first_uk(times: pd.Series | pd.Timestamp) -> pd.Timestamp:
    """One UTC time -> UK wall-clock time without a zone."""
    return vertex.to_uk(pd.Series([times])).iloc[0]


# --------------------------------------------------------------------------- calls

def prepare(log: pd.DataFrame, prices: dict) -> pd.DataFrame:
    """Log rows -> one row per call, oldest first, with:
    - cost_input / cost_thinking / cost_answer / cost (£; NaN for a model Google has never billed).
      Thinking is billed at the output rate.
    - send (1 = the first time this CV was seen, across the whole log) and Send (new CV / repeat).
    - the outcome flags empty_file, blank_answer, stopped and parsed.
    - follows_parse: a repeat whose previous send of the same CV came back parsed (a resend, not a retry)."""
    out = log.sort_values(["response_date", "request_id"]).reset_index(drop=True)
    for column in ("response_date", "ingested_at"):
        out[column] = pd.to_datetime(out[column], utc=True)
    out[TOKENS] = out[TOKENS].astype("float").fillna(0)  # a missing count is nothing billed
    rate = {kind: out["model_version"].map(lambda m: vertex.price(prices, PROJECT, m, kind)).astype("float")
            for kind in ("input", "output")}
    out["cost_input"] = out["prompt_token_count"] * rate["input"]
    out["cost_thinking"] = out["thoughts_token_count"] * rate["output"]
    out["cost_answer"] = out["candidates_token_count"] * rate["output"]
    out["cost"] = out[["cost_input", "cost_thinking", "cost_answer"]].sum(axis=1, min_count=3)
    out["send"] = out.groupby("cv_id").cumcount() + 1
    out["Send"] = out["send"].map(lambda n: NEW if n == 1 else REPEAT)
    out["finish_reason"] = out["finish_reason"].fillna(NO_REASON)
    out["empty_file"] = out["cv_id"] == EMPTY_CV
    out["blank_answer"] = ~out["empty_file"] & (out["candidates_token_count"] < BLANK_ANSWER)
    out["stopped"] = out["finish_reason"] != "STOP"
    out["parsed"] = ~(out["empty_file"] | out["blank_answer"] | out["stopped"])
    out["follows_parse"] = out.groupby("cv_id")["parsed"].shift(fill_value=False).astype(bool)
    return out


def within(calls: pd.DataFrame, start: pd.Timestamp, models: list[str] | None = None) -> pd.DataFrame:
    calls = calls[calls["response_date"] >= start]
    return calls[calls["model_version"].isin(models)] if models else calls


def not_parsed_reasons(calls: pd.DataFrame) -> pd.Series:
    """CVs with no full answer in these calls -> one reason each, the most telling first:
    an empty file, then a non-STOP finish, else a blank answer."""
    failing = calls[~calls["cv_id"].isin(calls.loc[calls["parsed"], "cv_id"])]
    g = failing.groupby("cv_id")
    return pd.Series([EMPTY_FILE if e else STOPPED if s else BLANK
                      for e, s in zip(g["empty_file"].any(), g["stopped"].any())],
                     index=g["empty_file"].any().index, dtype="object")


def tiles(calls: pd.DataFrame) -> dict:
    """Headline numbers. Cost per CV divides every call (repeats and failed parses too) by the CVs
    that were parsed: what one parsed CV really costs."""
    sent = calls["cv_id"].nunique()
    reasons = not_parsed_reasons(calls).value_counts()
    parsed = sent - int(reasons.sum())
    cost = calls["cost"].sum(min_count=1)
    return {"sent": sent, "parsed": parsed, "calls": len(calls), "repeats": int((calls["send"] > 1).sum()),
            "not_parsed": {reason: int(reasons.get(reason, 0)) for reason in (BLANK, EMPTY_FILE, STOPPED)},
            "cost": cost, "cost_per_cv": cost / parsed if parsed and pd.notna(cost) else None,
            "cost_per_call": cost / len(calls) if len(calls) and pd.notna(cost) else None}


def not_parsed_text(counts: dict) -> str | None:
    """'3 blank · 1 empty file': only the reasons that happened."""
    words = {BLANK: "blank", EMPTY_FILE: "empty file", STOPPED: "stopped"}
    text = " · ".join(f"{n:,} {words[reason]}" for reason, n in counts.items() if n)
    return text or None


def repeat_split(calls: pd.DataFrame) -> dict:
    """Repeat sends, split by how the previous send of the same CV went. Most follow a parse that
    worked (the same file sent again), so a repeat on its own doesn't mean the earlier send failed."""
    repeats = calls[calls["send"] > 1]
    after_parse = int(repeats["follows_parse"].sum())
    return {"repeats": len(repeats), "after_parse": after_parse, "after_failure": len(repeats) - after_parse}


def repeats_text(split: dict) -> str:
    """The 'Sent N×' note under the CVs table, with this period's split."""
    text = "**Sent N×:** the same CV sent more than once, seconds to hours apart; every send is charged. "
    n = split["repeats"]
    if not n:
        return text + "No repeat sends in this period."
    return (text + f"Of this period's {n:,} repeat send{'s' if n != 1 else ''}, {split['after_parse']:,} came "
            f"after a parse that worked (the same file sent again, not a failure) and {split['after_failure']:,} "
            "after one that failed.")


def log_check(calls: pd.DataFrame, google_calls: pd.DataFrame, start: pd.Timestamp,
              models: list[str] | None = None) -> dict:
    """The log against Google's own count (Cloud Monitoring) since `start`: calls Google counted,
    calls it refused or errored (those never reach the log), and how long rows take to land."""
    google = google_calls[(google_calls["project_id"] == PROJECT) & (google_calls["time"] >= start.floor("min"))]
    if models:
        google = google[google["Model"].isin(models)]
    delay = (calls["ingested_at"] - calls["response_date"]).dt.total_seconds().median()
    return {"google": int(google["calls"].sum()), "failed": int(google.loc[google["Result"] != vertex.OK, "calls"].sum()),
            "logged": len(calls), "delay_s": None if pd.isna(delay) else float(delay)}


# --------------------------------------------------------------------------- charts

def over_time(calls: pd.DataFrame, bucket: str) -> pd.DataFrame:
    """Calls and cost per UK hour ('h') or day ('D'), split new CV / repeat send."""
    t = calls.assign(time=vertex.to_uk(calls["response_date"]).dt.floor(bucket))
    return (t.groupby(["time", "Send"], as_index=False)
             .agg(calls=("request_id", "size"), cost=("cost", lambda s: s.sum(min_count=1))))


def funnel(ga4: pd.DataFrame, start: pd.Timestamp, parsed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the CV wizard steps since `start`, GA4 counts by board). GA4 rows are hourly counts per board
    (billing_data.cv_wizard_ga4_hourly); the parse step comes from the log."""
    rows = ga4[pd.to_datetime(ga4["hour"], utc=True) >= start.floor("h")]
    counts = ["import_views", "personal_info", "completed"]
    total = rows[counts].sum()
    steps = pd.DataFrame({
        "Step": ["1. Opened the CV import page", "2. CV parsed", "3. Reached personal details",
                 "4. Finished the CV wizard"],
        "Source": ["GA4", "Parse log", "GA4", "GA4"],
        "Count": [int(total["import_views"]), int(parsed), int(total["personal_info"]), int(total["completed"])]})
    steps["Label"] = steps["Count"].map("{:,}".format)
    boards = rows.groupby("board", as_index=False)[counts].sum()
    boards[counts] = boards[counts].astype("int64")
    return steps, boards.rename(columns={"board": "Board", "import_views": "Import page", "personal_info":
                                         "Personal details", "completed": "Finished"})


def token_mix(calls: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(share of tokens and of cost by input / thinking / answer, per-call averages + thinking's
    share of the cost)."""
    tokens = [calls["prompt_token_count"].sum(), calls["thoughts_token_count"].sum(),
              calls["candidates_token_count"].sum()]
    costs = [calls["cost_input"].sum(), calls["cost_thinking"].sum(), calls["cost_answer"].sum()]
    mix = pd.DataFrame({"Part": PARTS * 2, "Measure": ["Tokens"] * 3 + ["Cost"] * 3,
                        "Value": [float(v) for v in tokens + costs], "order": [0, 1, 2] * 2})
    totals = mix.groupby("Measure")["Value"].transform("sum")
    mix["Share"] = mix["Value"] / totals.where(totals > 0)
    cost = sum(costs)
    summary = {"input": calls["prompt_token_count"].mean(), "thinking": calls["thoughts_token_count"].mean(),
               "answer": calls["candidates_token_count"].mean(),
               "thinking_cost_share": costs[1] / cost if cost > 0 else None}
    return mix, summary


def daily_cost(calls: pd.DataFrame, start: pd.Timestamp, now: datetime) -> pd.DataFrame:
    """Cost per UK day, with the period's first day labelled if it starts mid-day and today as
    'so far', so a short bar isn't read as a quiet day."""
    t = calls.assign(day=vertex.to_uk(calls["response_date"]).dt.floor("D"))
    daily = t.groupby("day", as_index=False).agg(cost=("cost", lambda s: s.sum(min_count=1)),
                                                 calls=("request_id", "size"), cvs=("cv_id", "nunique"))
    daily["per_cv"] = daily["cost"] / daily["cvs"]
    first, today = first_uk(start), first_uk(pd.Timestamp(now)).floor("D")

    def label(day: pd.Timestamp) -> str:
        if day == today:
            return f"{day:%a %d %b} (so far)"
        if day == first.floor("D") and first != day:
            return f"{day:%a %d %b} (from {first:%H:%M})"
        return f"{day:%a %d %b}"
    daily["Day"] = daily["day"].map(label)
    return daily


def bill_check(calls: pd.DataFrame, billing: pd.DataFrame, start: pd.Timestamp,
               models: list[str] | None = None) -> dict | None:
    """The cost estimate against the bill: whole UTC days that are both fully logged (logging began
    mid-day on 4 Dec) and fully billed (up to the day before the export's last run), from `start`'s
    day. `calls` must hold the whole log, not just the period. None until such a day exists."""
    vertex_rows = billing[(billing["service"] == "Vertex AI") & (billing["project_id"] == PROJECT)]
    if models:
        vertex_rows = vertex_rows[vertex_rows["sku"].map(lambda sku: (vertex.sku_model(sku) or ("",))[0]).isin(models)]
        calls = calls[calls["model_version"].isin(models)]
    exported = billing.loc[billing["project_id"] == PROJECT, "last_export"].max()
    if vertex_rows.empty or pd.isna(exported):
        return None
    last_day = pd.Timestamp(exported).tz_convert("UTC").normalize().tz_localize(None) - timedelta(days=1)
    first_logged = LIVE_FROM.ceil("D").tz_localize(None)  # the first whole UTC day in the log
    first_day = max(first_logged, start.tz_convert("UTC").normalize().tz_localize(None))
    if first_day > last_day:
        return None
    billed = vertex_rows[pd.to_datetime(vertex_rows["day"]).between(first_day, last_day)]
    call_days = calls["response_date"].dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
    return {"first_day": first_day.date(), "last_day": last_day.date(),
            "billed": float(billed["cost_gbp"].sum()),
            "estimated": float(calls.loc[call_days.between(first_day, last_day), "cost"].sum())}


def run_rate(google_calls: pd.DataFrame, cost_per_call: float | None, now: datetime) -> dict | None:
    """A month at the current pace: Google's successful CV parsing calls per day over the last
    7 days (or since production traffic began, if later) × the cost of a call."""
    if cost_per_call is None:
        return None
    since = max(PRODUCTION_FROM, pd.Timestamp(now) - timedelta(days=7))
    days = (pd.Timestamp(now) - since).total_seconds() / 86400
    ok = google_calls[(google_calls["project_id"] == PROJECT) & (google_calls["Result"] == vertex.OK)
                      & (google_calls["time"] >= since)]
    per_day = ok["calls"].sum() / days
    return {"since": first_uk(since), "per_day": float(per_day), "per_month": float(per_day * cost_per_call * 30)}


# --------------------------------------------------------------------------- tables

def finish_reasons(calls: pd.DataFrame) -> pd.DataFrame:
    counts = calls["finish_reason"].value_counts()
    table = counts.rename_axis("Finish reason").reset_index(name="Calls")
    table["Share"] = table["Calls"] / table["Calls"].sum()
    table["Meaning"] = table["Finish reason"].map(FINISH_MEANINGS).fillna("Not a reason Google documents")
    return table


def cv_table(calls: pd.DataFrame) -> pd.DataFrame:
    """One row per CV, latest first: when it was parsed, how often it was sent, tokens and cost over
    every send, and anything that needs a look."""
    g = calls.groupby("cv_id")
    reasons = not_parsed_reasons(calls)
    table = pd.DataFrame({
        "First parsed (UK)": vertex.to_uk(g["response_date"].min()),
        "Last parsed (UK)": vertex.to_uk(g["response_date"].max()),
        "Sends": g.size(),
        "CV input tokens": g["prompt_token_count"].max(),
        "Thinking tokens": g["thoughts_token_count"].sum(),
        "Answer tokens": g["candidates_token_count"].sum(),
        "Cost (£)": g["cost"].sum(min_count=1),
        "Finish": g["finish_reason"].agg(lambda s: ", ".join(sorted(s.unique()))),
        "Model": g["model_version"].agg(lambda s: ", ".join(sorted(s.dropna().unique()))),
        "_blank": g["blank_answer"].sum(),
    })
    table["Parsed"] = ~table.index.isin(reasons.index)

    def flags(cv: str, row) -> str:
        f = []
        reason = reasons.get(cv)
        if reason == STOPPED:
            f.append(f"{STOPPED} ({', '.join(r for r in row['Finish'].split(', ') if r != 'STOP')})")
        elif reason:
            f.append(reason)
        elif row["_blank"]:  # parsed in the end, after a blank answer
            f.append(f"{BLANK} ({int(row['_blank'])} of {row['Sends']})")
        if row["Sends"] > 1:
            f.append(f"Sent {row['Sends']}×")
        return " · ".join(f)
    table["Needs a look"] = [flags(cv, row) for cv, row in table.iterrows()]
    for column in ("Sends", "CV input tokens", "Thinking tokens", "Answer tokens"):
        table[column] = table[column].astype("int64")
    table.index = table.index.str[:10]
    table.index.name = "CV"
    return (table.drop(columns="_blank").sort_values("Last parsed (UK)", ascending=False).reset_index()
                 [["CV", "First parsed (UK)", "Last parsed (UK)", "Sends", "Parsed", "CV input tokens",
                   "Thinking tokens", "Answer tokens", "Cost (£)", "Finish", "Model", "Needs a look"]])


def needs_a_look(table: pd.DataFrame) -> pd.DataFrame:
    """The CVs with a flag: those never parsed first, then the rest (repeats, a blank answer before a
    parse), each latest first."""
    flagged = table[table["Needs a look"] != ""]
    return pd.concat([flagged[~flagged["Parsed"]], flagged[flagged["Parsed"]]]).reset_index(drop=True)
