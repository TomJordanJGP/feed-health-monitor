"""Display logic for the Vertex AI tab: every Gemini call, from Cloud Monitoring, priced from billing.

The billing export stops at the hour and has no call count. Cloud Monitoring keeps each Vertex call
in one-minute slots: `model_invocation_count` (labels: model, method, response code) and
`token_count` (input / output tokens). Cost = tokens x the average price Google actually billed for
that model (billing_data.v_api_usage), so it matches the invoice and shows today's calls before the
billing export catches up.

Pure pandas, no Streamlit import, so it is tested headless (tests/test_vertex.py). `fetch_series`
takes any requests-style session, so the tests pass a fake one.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

import pandas as pd

from dashboard.helpers import DASH

MONITORING = "https://monitoring.googleapis.com/v3/projects/{project}/timeSeries"
CALLS_METRIC = "aiplatform.googleapis.com/publisher/online_serving/model_invocation_count"
TOKENS_METRIC = "aiplatform.googleapis.com/publisher/online_serving/token_count"
HISTORY_DAYS = 400  # everything Monitoring still holds (a few hundred points)

# Projects that call Vertex, and what for (Tom, 2026-11-28: CV parsing is the only Vertex user in
# site-monitoring; Profile Matching has its own project)
PROJECTS = {"site-monitoring-421401": "CV parsing", "jgp-profile-matching": "Profile Matching"}

# Period label -> (how far back, chart bucket). One minute is as close to one call as Google records.
PERIODS = {
    "Last 24 hours": (timedelta(hours=24), "min"),
    "Last 7 days": (timedelta(days=7), "h"),
    "Last 30 days": (timedelta(days=30), "D"),
    "Last 90 days": (timedelta(days=90), "D"),
    "All": (None, "D"),
}
BUCKET_WORDS = {"min": "minute", "h": "hour", "D": "day"}
OK = "OK"
RESULTS = {"200": OK, "429": "Rate-limited (429)", "499": "Cancelled (499)"}

# Billing SKUs whose name doesn't carry the model id
SKU_MODELS = {"gemini mm embedding": "gemini-embedding-2"}
_GEMINI_SKU = re.compile(r"^(gemini [\d.]+(?: [a-z]+)*?)(?: global| regional| ga)? text (input|output) - predictions$")


# --------------------------------------------------------------------------- Monitoring

def fetch_series(session, project: str, metric: str, now: datetime) -> list[dict]:
    """Every time series of `metric` in `project` over HISTORY_DAYS, following page tokens.
    Raises on an HTTP error (e.g. 403 without Monitoring Viewer) so the tab can say so."""
    params = {"filter": f'metric.type="{metric}"',
              "interval.startTime": (now - timedelta(days=HISTORY_DAYS)).isoformat(),
              "interval.endTime": now.isoformat(), "pageSize": 100000}
    series: list[dict] = []
    while True:
        response = session.get(MONITORING.format(project=project), params=params, timeout=60)
        response.raise_for_status()
        body = response.json()
        series += body.get("timeSeries", [])
        if not body.get("nextPageToken"):
            return series
        params["pageToken"] = body["nextPageToken"]


def _points(series: list[dict], project: str, labels: list[str]) -> pd.DataFrame:
    rows = []
    for ts in series:
        metric_labels = ts.get("metric", {}).get("labels", {})
        model = ts.get("resource", {}).get("labels", {}).get("model_user_id", "unknown")
        for point in ts.get("points", []):
            value = point.get("value", {})
            rows.append({"time": point["interval"]["startTime"], "project_id": project,
                         "Project": PROJECTS.get(project, project), "Model": model,
                         **{label: metric_labels.get(label, "") for label in labels},
                         "value": float(value.get("int64Value", value.get("doubleValue", 0)))})
    frame = pd.DataFrame(rows, columns=["time", "project_id", "Project", "Model", *labels, "value"])
    frame["time"] = pd.to_datetime(frame["time"], utc=True, format="ISO8601").dt.floor("min")
    return frame


def result_label(code: str) -> str:
    code = str(code or "")
    return RESULTS.get(code, f"Error ({code})" if code else "Unknown")


def calls_frame(series_by_project: dict[str, list[dict]]) -> pd.DataFrame:
    """One row per minute x project x model x method x result, with the number of calls."""
    parts = [_points(series, project, ["method", "response_code"]) for project, series in series_by_project.items()]
    f = pd.concat(parts, ignore_index=True) if parts else _points([], "", ["method", "response_code"])
    f["Result"] = f["response_code"].map(result_label)
    return (f.groupby(["time", "project_id", "Project", "Model", "method", "Result"], as_index=False)["value"].sum()
             .rename(columns={"method": "Method", "value": "calls"}))


def tokens_frame(series_by_project: dict[str, list[dict]]) -> pd.DataFrame:
    """One row per minute x project x model, with input and output tokens."""
    parts = [_points(series, project, ["type"]) for project, series in series_by_project.items()]
    f = pd.concat(parts, ignore_index=True) if parts else _points([], "", ["type"])
    f = f[f["type"].isin(["input", "output"])]
    wide = f.pivot_table(index=["time", "project_id", "Project", "Model"], columns="type", values="value",
                         aggfunc="sum", fill_value=0).reset_index()
    for column in ("input", "output"):
        if column not in wide:
            wide[column] = 0.0
    wide.columns.name = None
    return wide[["time", "project_id", "Project", "Model", "input", "output"]]


# --------------------------------------------------------------------------- prices

def sku_model(sku: str) -> tuple[str, str] | None:
    """Billing SKU -> (model id as Monitoring names it, 'input' / 'output'), or None.
    'Gemini 3.5 Flash Lite Global Text Output - Predictions' -> ('gemini-3.5-flash-lite', 'output')."""
    name = " ".join(str(sku).lower().split())
    for prefix, model in SKU_MODELS.items():
        if name.startswith(prefix + " -"):
            return (model, "input") if "input" in name else None
    match = _GEMINI_SKU.match(name)
    return (match.group(1).replace(" ", "-"), match.group(2)) if match else None


def token_prices(billing: pd.DataFrame) -> dict[tuple[str, str, str], float]:
    """£ per token that Google billed, per (project_id, model, input/output), averaged over all
    billing history (so free usage and regional/global SKUs are blended in), plus ('*', model, type)
    over every project as the fallback. Built from v_api_usage rows (columns service, sku,
    project_id, units, cost_gbp)."""
    vertex = billing[billing["service"] == "Vertex AI"]
    mapped = vertex.assign(key=vertex["sku"].map(sku_model)).dropna(subset=["key"])
    if mapped.empty:
        return {}
    mapped = mapped.assign(model=mapped["key"].str[0], type=mapped["key"].str[1])
    prices: dict[tuple[str, str, str], float] = {}
    for keys in (["project_id", "model", "type"], ["model", "type"]):
        sums = mapped.groupby(keys)[["units", "cost_gbp"]].sum()
        for index, row in sums[sums["units"] > 0].iterrows():
            key = index if len(keys) == 3 else ("*", *index)
            prices[key] = row["cost_gbp"] / row["units"]
    return prices


def _price(prices: dict, project_id: str, model: str, kind: str) -> float | None:
    return prices.get((project_id, model, kind), prices.get(("*", model, kind)))


def priced(tokens: pd.DataFrame, prices: dict) -> pd.DataFrame:
    """Adds cost (£; NaN when Google has never billed that model)."""
    def cost(row) -> float:
        p_in, p_out = (_price(prices, row["project_id"], row["Model"], kind) for kind in ("input", "output"))
        if (p_in is None and row["input"]) or (p_out is None and row["output"]):
            return float("nan")
        return row["input"] * (p_in or 0) + row["output"] * (p_out or 0)
    out = tokens.copy()
    out["cost"] = out.apply(cost, axis=1) if len(out) else pd.Series(dtype=float)
    return out


def unpriced_models(tokens: pd.DataFrame) -> list[str]:
    return sorted(tokens.loc[tokens["cost"].isna(), "Model"].unique())


# --------------------------------------------------------------------------- tab

def window_start(period: str, now: datetime, first: datetime | None) -> datetime | None:
    back, _ = PERIODS[period]
    return now - back if back is not None else first


def within(f: pd.DataFrame, start: datetime | None) -> pd.DataFrame:
    return f if start is None else f[f["time"] >= pd.Timestamp(start)]


def _ok_calls(calls: pd.DataFrame) -> float:
    return calls.loc[calls["Result"] == OK, "calls"].sum()


def tiles(calls: pd.DataFrame, tokens: pd.DataFrame) -> dict:
    """Headline numbers. Per-call figures divide by successful calls: failed calls use no tokens."""
    ok = _ok_calls(calls)
    cost = tokens["cost"].sum(min_count=1)
    return {"calls": calls["calls"].sum(), "failed": calls["calls"].sum() - ok, "cost": cost,
            "cost_per_call": cost / ok if ok and pd.notna(cost) else None,
            "input_per_call": tokens["input"].sum() / ok if ok else None,
            "output_per_call": tokens["output"].sum() / ok if ok else None}


def to_uk(times: pd.Series) -> pd.Series:
    """UTC -> UK wall-clock time without a zone, for tables and charts. Altair sends zone-less times
    as plain strings that the browser reads as its own local time, so the chart shows these clock
    times as they are, wherever it's viewed."""
    return times.dt.tz_convert("Europe/London").dt.tz_localize(None)


def chart_frames(calls: pd.DataFrame, tokens: pd.DataFrame, bucket: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(cost per bucket x model, with calls and tokens for the tooltip; calls per bucket x result).
    Buckets are cut in UK time, so a day is a UK day."""
    calls, tokens = calls.assign(time=to_uk(calls["time"])), tokens.assign(time=to_uk(tokens["time"]))
    calls["time"], tokens["time"] = calls["time"].dt.floor(bucket), tokens["time"].dt.floor(bucket)
    model_calls = (calls[calls["Result"] == OK].groupby(["time", "Project", "Model"], as_index=False)["calls"].sum())
    cost = (tokens.groupby(["time", "Project", "Model"], as_index=False)
                  .agg(input=("input", "sum"), output=("output", "sum"), cost=("cost", lambda s: s.sum(min_count=1))))
    cost = cost.merge(model_calls, on=["time", "Project", "Model"], how="outer").fillna({"input": 0, "output": 0, "calls": 0})
    cost["cost_per_call"] = cost["cost"] / cost["calls"].where(cost["calls"] > 0)
    results = calls.groupby(["time", "Result"], as_index=False)["calls"].sum()
    return cost.sort_values("time").reset_index(drop=True), results.sort_values("time").reset_index(drop=True)


def model_table(calls: pd.DataFrame, tokens: pd.DataFrame, prices: dict) -> pd.DataFrame:
    """One row per project x model: calls, failed, tokens, cost, cost per call, prices per 1M tokens."""
    keys = ["project_id", "Project", "Model"]
    counted = calls.assign(ok=calls["calls"].where(calls["Result"] == OK, 0)).groupby(keys, as_index=False).agg(
        Calls=("calls", "sum"), ok=("ok", "sum"))
    used = tokens.groupby(keys, as_index=False).agg(input=("input", "sum"), output=("output", "sum"),
                                                    cost=("cost", lambda s: s.sum(min_count=1)))
    t = counted.merge(used, on=keys, how="outer").fillna({"Calls": 0, "ok": 0, "input": 0, "output": 0})
    t["Failed"] = t["Calls"] - t["ok"]
    t["Cost per call (£)"] = t["cost"] / t["ok"].where(t["ok"] > 0)
    for kind in ("input", "output"):  # text: a dash where Google has no such price (embeddings have no output)
        t[f"£ per 1M {kind}"] = [(f"£{p * 1e6:,.4f}" if (p := _price(prices, r.project_id, r.Model, kind)) is not None
                                  else DASH) for r in t.itertuples()]
    t = t.sort_values("cost", ascending=False, na_position="last")
    t[["Calls", "Failed", "input", "output"]] = t[["Calls", "Failed", "input", "output"]].astype("int64")
    return t.rename(columns={"input": "Input tokens", "output": "Output tokens", "cost": "Est. cost (£)"})[
        ["Project", "Model", "Calls", "Failed", "Input tokens", "Output tokens", "Est. cost (£)",
         "Cost per call (£)", "£ per 1M input", "£ per 1M output"]].reset_index(drop=True)


def _results_text(group: pd.DataFrame) -> str:
    counts = group.groupby("Result")["calls"].sum()
    if list(counts.index) == [OK]:
        return OK
    return ", ".join(f"{result} {int(n):,}" for result, n in counts.items())


def call_log(calls: pd.DataFrame, tokens: pd.DataFrame) -> pd.DataFrame:
    """One row per minute x project x model, newest first: calls, results, tokens, cost."""
    keys = ["time", "Project", "Model"]
    counted = calls.groupby(keys, as_index=False).agg(Calls=("calls", "sum"), Method=("Method", lambda s: ", ".join(sorted(set(s)))))
    results = pd.DataFrame([(*key, _results_text(group)) for key, group in calls.groupby(keys)], columns=[*keys, "Result"])
    used = tokens.groupby(keys, as_index=False).agg(input=("input", "sum"), output=("output", "sum"),
                                                    cost=("cost", lambda s: s.sum(min_count=1)))
    log = counted.merge(results, on=keys, how="left").merge(used, on=keys, how="outer")
    # Minutes with tokens but no call: the answer of a call counted in an earlier minute
    log = log.fillna({"Calls": 0, "input": 0, "output": 0, "Method": DASH, "Result": DASH})
    log[["Calls", "input", "output"]] = log[["Calls", "input", "output"]].astype("int64")
    log["time"] = to_uk(log["time"])
    log = log.sort_values(["time", "Project", "Model"], ascending=[False, True, True])
    return log.rename(columns={"time": "Time (UK)", "input": "Input tokens", "output": "Output tokens",
                               "cost": "Est. cost (£)"})[
        ["Time (UK)", "Project", "Model", "Method", "Calls", "Result", "Input tokens", "Output tokens",
         "Est. cost (£)"]].reset_index(drop=True)


def reconcile(tokens: pd.DataFrame, billing: pd.DataFrame, project_ids: list[str], start: datetime | None,
              models: list[str] | None = None) -> dict | None:
    """The check on the estimate: estimated vs billed Vertex cost for these projects (and models, if
    given) over whole UTC days the billing export covers: from `start`'s day (or the first day
    billed, if later: calls before the export's history have no bill to check against) to the day
    before its last export. `tokens` must hold whole days, not cut at `start`. None when there's no
    such day."""
    vertex = billing[(billing["service"] == "Vertex AI") & billing["project_id"].isin(project_ids)]
    if models:
        vertex = vertex[vertex["sku"].map(lambda sku: (sku_model(sku) or ("",))[0]).isin(models)]
        tokens = tokens[tokens["Model"].isin(models)]
    if vertex.empty:
        return None
    days = pd.to_datetime(vertex["day"])
    # how far the export has got: the project's latest row of any service (a day without Vertex
    # calls has no Vertex row, but is still billed: nothing)
    exported = billing.loc[billing["project_id"].isin(project_ids), "last_export"].max()
    last_day = pd.Timestamp(exported).tz_convert("UTC").normalize().tz_localize(None) - timedelta(days=1)
    first_day = days.min() if start is None else max(days.min(), pd.Timestamp(start.date()))
    if first_day > last_day:
        return None
    rows = vertex[days.between(first_day, last_day)]
    token_days = tokens["time"].dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
    estimate = tokens.loc[tokens["project_id"].isin(project_ids) & token_days.between(first_day, last_day), "cost"]
    return {"first_day": first_day.date(), "last_day": last_day.date(),
            "billed": float(rows["cost_gbp"].sum()), "estimated": float(estimate.sum())}
