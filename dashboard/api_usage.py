"""Display logic for the API usage tab: Google API costs from billing_data.v_api_usage, in GBP.

Pure pandas, no Streamlit import, so it is tested headless (tests/test_api_usage.py). The view
holds one row per day x billing account x project x SKU x API key x caller; everything here
filters and regroups those rows in memory.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from dashboard.helpers import DASH, monitor_state

PERIODS = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90, "Last 12 months": None}  # None = by month
SPLITS = {"API": ["API"], "SKU": ["API", "SKU"], "Project": ["Project"], "API key": ["API key"], "Caller": ["Caller"]}
NO_KEY = "No API key"
NOT_LABELLED = "Not labelled"
EVERYTHING_ELSE = "Everything else"
FRESH_ORANGE_HOURS = 24
FRESH_RED_HOURS = 48

# Google's pricing unit -> (usage suffix, price multiplier, price unit)
UNITS = {
    "count": ("", 1000, "per 1,000"),
    "tebibyte": (" TiB", 1, "per TiB"),
    "gibibyte": (" GiB", 1, "per GiB"),
    "mebibyte": (" MiB", 1024, "per GiB"),
    "gibibyte month": (" GiB-months", 1, "per GiB-month"),
    "gibibyte hour": (" GiB-hours", 1, "per GiB-hour"),
    "hour": (" hours", 1, "per hour"),
    "month": (" months", 1, "per month"),
}
TABLE_COLUMNS = ["Usage", "Cost (£)", "Price", "Free usage", "Share", "vs previous period"]


@dataclass(frozen=True)
class Window:
    start: date
    end: date
    prev_start: date
    prev_end: date


def period_window(today: date, days: int) -> Window:
    """The last `days` days up to and including today, and the same length just before."""
    start = today - timedelta(days=days - 1)
    prev_end = start - timedelta(days=1)
    return Window(start, today, prev_end - timedelta(days=days - 1), prev_end)


def _months_back(day: date, months: int) -> date:
    """The 1st of the month `months` before `day`'s month."""
    index = day.year * 12 + day.month - 1 - months
    return date(index // 12, index % 12 + 1, 1)


def months_window(today: date, months: int) -> Window:
    """This month so far and the `months - 1` whole months before it, so a monthly chart has no
    part-month first bar; the previous period is the `months` whole months before that."""
    start = _months_back(today, months - 1)
    return Window(start, today, _months_back(start, months), start - timedelta(days=1))


def _month_end(day: date) -> date:
    return _months_back(day, -1) - timedelta(days=1)


def period_options(first_day: date, today: date) -> dict[str, int | None | date]:
    """The Period dropdown: the rolling PERIODS, then every calendar month with data, newest first
    ("This month (December 2026)", "November 2026", ...). A month's value is its 1st."""
    options: dict[str, int | None | date] = dict(PERIODS)
    month = today.replace(day=1)
    options[f"This month ({month:%B %Y})"] = month
    while month > first_day.replace(day=1):
        month = _months_back(month, 1)
        options[f"{month:%B %Y}"] = month
    return options


def window_for(period: int | None | date, today: date) -> tuple[Window, bool]:
    """The window for a period_options value, and whether to chart it by month. A calendar month
    runs to its last day (or today) and compares with the whole month before."""
    if isinstance(period, date):
        previous = _months_back(period, 1)
        return Window(period, min(_month_end(period), today), previous, _month_end(previous)), False
    return (months_window(today, 12), True) if period is None else (period_window(today, period), False)


def allowance_month(period: int | None | date, today: date) -> tuple[date, date]:
    """The month the free-allowance panel shows: the chosen calendar month, else this month."""
    start = period if isinstance(period, date) else today.replace(day=1)
    return start, min(_month_end(start), today)


def _key_label(suffix, platform, names: dict) -> str | None:
    if not isinstance(suffix, str) or not suffix:
        return None
    if names.get(suffix):
        return f"{names[suffix]} (…{suffix})"
    return f"…{suffix} ({platform})" if isinstance(platform, str) and platform else f"…{suffix}"


def usage_frame(rows: pd.DataFrame, names: dict | None = None) -> pd.DataFrame:
    """View rows with plain dtypes and the display columns each split groups by. `names` maps an
    API key's last 4 characters to a friendly name (from the app's secrets, never the repo)."""
    names = names or {}
    f = rows.copy()
    f["day"] = pd.to_datetime(f["day"].astype(str)).astype("datetime64[ns]")
    for col in ("units", "cost_native", "cost_gbp"):
        f[col] = pd.to_numeric(f[col], errors="coerce").astype(float).fillna(0.0)
    f["rate_estimated"] = f["rate_estimated"].eq(True).fillna(False).astype(bool)
    # Google's invoice rounding lines carry a cost (fractions of a penny) but no real usage
    invoice = f["service"].eq("Invoice")
    f.loc[invoice, "units"] = 0.0
    f.loc[invoice, "unit"] = None
    f["last_export"] = pd.to_datetime(f["last_export"], utc=True)
    keys = [_key_label(s, p, names) for s, p in zip(f["key_suffix"], f["platform"])]
    f["API"] = f["service"].fillna(DASH)
    f["SKU"] = f["sku"].fillna(DASH)
    f["Project"] = f["project_name"].fillna(DASH)
    f["API key"] = [k or NO_KEY for k in keys]
    f["Caller"] = [k or (c if isinstance(c, str) and c else NOT_LABELLED) for k, c in zip(keys, f["caller"])]
    # Usage Google charged nothing for: inside a free allowance (e.g. the first calls each month)
    f["free_units"] = f["units"].where(f["cost_native"] == 0, 0.0)
    return f


def _between(f: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    return f[(f["day"] >= pd.Timestamp(start)) & (f["day"] <= pd.Timestamp(end))]


def money(value: float) -> str:
    """£ with enough decimals to read a unit price: £1,234.50, £0.100, £0.0022."""
    if value == 0 or abs(value) >= 1:
        return f"£{value:,.2f}"
    if abs(value) >= 0.01:
        return f"£{value:.3f}"
    decimals = -math.floor(math.log10(abs(value))) + 1  # two significant figures
    return f"£{value:.{decimals}f}"


def _amount(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:,.0f}"
    if abs(value) >= 1:
        return f"{value:,.2f}"
    if value != 0 and abs(value) < 0.001:
        return "<0.001"  # e.g. a few bytes of storage; .3g would print 3.29e-06
    return f"{value:.3g}"


def _usage_text(units: float, unit) -> str:
    suffix = UNITS.get(unit, (f" {unit}", 1, ""))[0] if isinstance(unit, str) else ""
    return f"{_amount(units)}{suffix}"


def _price_text(cost: float, units: float, free: float, unit, quantity: float | None = None) -> str:
    """Cost per paid unit. `quantity` (the list price's, e.g. 1M) puts it in the list price's terms."""
    if cost == 0 and units > 0:
        return "Free"
    paid = units - free
    if not isinstance(unit, str) or paid <= 0:
        return DASH
    if quantity:
        return f"{money(cost / paid * quantity)} {_per(quantity, unit)}"
    _, scale, per = UNITS.get(unit, ("", 1, f"per {unit}"))
    return f"{money(cost / paid * scale)} {per}"


def _change_text(current: float, previous) -> str:
    if previous is None or pd.isna(previous) or abs(previous) < 0.005:
        return "new" if abs(current) >= 0.005 else DASH
    change = (current - previous) / abs(previous)
    if abs(change) < 0.005:
        return "0%"
    return f"{'▲' if change > 0 else '▼'} {abs(change):.0%}"


def usage_table(f: pd.DataFrame, split: str, window: Window, prices: dict | None = None,
                month_used: dict | None = None, month_label: str = "this month") -> pd.DataFrame:
    """One row per value of the split in the window, biggest cost first. Usage, price and free
    usage only where the row has a single pricing unit (calls and TiB don't add up). Split by SKU
    with `prices` (from price_lists), it adds Google's list price for each SKU; `month_used`
    (from month_usage, for the month called `month_label`) adds how close it came to a cheaper tier."""
    cols = SPLITS[split]
    with_list = split == "SKU" and prices is not None
    # List price sits next to Price, so what was paid and Google's list compare side by side
    columns = TABLE_COLUMNS[:3] + ["List price"] + TABLE_COLUMNS[3:] if with_list else TABLE_COLUMNS
    current = _between(f, window.start, window.end)
    if current.empty:
        return pd.DataFrame(columns=cols + columns)
    grouped = current.groupby(cols, dropna=False).agg(
        cost=("cost_gbp", "sum"), units=("units", "sum"), free=("free_units", "sum"),
        n_units=("unit", "nunique"), unit=("unit", "first"), sku_id=("sku_id", "first")).reset_index()
    previous = _between(f, window.prev_start, window.prev_end).groupby(cols, dropna=False)["cost_gbp"].sum()
    total = grouped["cost"].sum()
    grouped = grouped.sort_values(["cost", *cols], ascending=[False, *[True] * len(cols)]).reset_index(drop=True)

    def per_row(r) -> dict:
        one_unit = r["n_units"] == 1
        tiers = prices.get(r["sku_id"]) if with_list else None
        quantity = float(tiers["per_quantity"].iloc[-1]) if tiers is not None else None
        key = tuple(r[c] for c in cols) if len(cols) > 1 else r[cols[0]]
        return {
            "Usage": _usage_text(r["units"], r["unit"]) if one_unit else DASH,
            "Cost (£)": round(float(r["cost"]), 2),
            "Price": _price_text(r["cost"], r["units"], r["free"], r["unit"], quantity) if one_unit else DASH,
            "Free usage": _usage_text(r["free"], r["unit"]) if one_unit and r["free"] > 0 else DASH,
            "Share": round(float(r["cost"]) / total * 100, 1) if total > 0 else 0.0,
            "vs previous period": _change_text(r["cost"], previous.get(key)),
        }

    details = pd.DataFrame([per_row(r) for _, r in grouped.iterrows()], columns=TABLE_COLUMNS)
    if with_list:
        used = month_used or {}
        details["List price"] = [
            list_price_text(prices[sku], used.get(sku), month_label) if sku in prices else DASH
            for sku in grouped["sku_id"]]
    table = pd.concat([grouped[cols].reset_index(drop=True), details[columns]], axis=1)
    table["Share"] = table["Share"].astype(float)
    return table


# --------------------------------------------------------------------------- list prices

INTERVAL_WORDS = {"MONTHLY": "a month", "DAILY": "a day"}
UNIT_NAMES = {  # Google's pricing unit -> (plural suffix after an amount, singular after "per")
    "count": ("", ""), "tebibyte": (" TiB", "TiB"), "gibibyte": (" GiB", "GiB"), "mebibyte": (" MiB", "MiB"),
    "gibibyte month": (" GiB-months", "GiB-month"), "gibibyte hour": (" GiB-hours", "GiB-hour"),
    "gibibyte second": (" GiB-seconds", "GiB-second"), "hour": (" hours", "hour"), "minute": (" minutes", "minute"),
    "second": (" seconds", "second"), "month": (" months", "month"),
}
ALLOWANCE_ORANGE = 0.8
ALLOWANCE_COLUMNS = ["Status", "Account", "API", "SKU", "Used this month", "Free allowance", "Used %"]


def price_lists(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """billing_data.v_sku_prices rows -> {sku_id: its tiers in order}."""
    rows = rows.copy()
    for col in ("tier_start", "per_quantity", "price_gbp"):
        rows[col] = pd.to_numeric(rows[col], errors="coerce").astype(float)
    rows = rows.sort_values(["sku_id", "tier_index"])
    return {sku: tiers.reset_index(drop=True) for sku, tiers in rows.groupby("sku_id")}


def free_allowance(tiers: pd.DataFrame) -> float | None:
    """The free amount per period: a first tier priced 0 followed by a paid one. None if the SKU
    is always free or never free."""
    if len(tiers) > 1 and tiers["price_gbp"].iloc[0] == 0 and (tiers["price_gbp"].iloc[1:] > 0).any():
        return float(tiers["tier_start"].iloc[1])
    return None


def _quantity(amount: float, unit) -> str:
    """An amount in words: whole numbers without decimals (1 TiB, 5,000), others as _amount."""
    text = f"{int(amount):,}" if float(amount).is_integer() else _amount(amount)
    return f"{text}{UNIT_NAMES.get(unit, (f' {unit}', unit))[0]}"


def _free_quantity(amount: float, unit) -> str:
    """A free allowance: storage reads '10 GiB free a month', not '10 GiB-months a month'."""
    return _quantity(amount, "gibibyte" if unit == "gibibyte month" else unit)


def _per(quantity: float, unit) -> str:
    name = UNIT_NAMES.get(unit, (f" {unit}", unit))[1]
    if unit == "count":
        if quantity == 1:
            return "each"
        return f"per {quantity / 1e6:g}M" if quantity >= 1e6 and quantity % 1e6 == 0 else f"per {quantity:,.0f}"
    return f"per {name}" if quantity == 1 else f"per {quantity:,.0f} {name}"


def list_price_text(tiers: pd.DataFrame, used: float | None = None, month_label: str = "this month") -> str:
    """Google's tiers in words: '5,000 free a month, then £12.78 per 1,000; £10.22 per 1,000 from
    100,000'. With a month's usage, notes how close it came to a cheaper tier."""
    unit = tiers["unit"].iloc[0]
    paid = tiers[tiers["price_gbp"] > 0]
    if paid.empty:
        return "Free"
    rates = []
    for _, t in paid.iterrows():
        rate = f"{money(t['price_gbp'])} {_per(t['per_quantity'], unit)}"
        rates.append(rate if t["tier_start"] == paid["tier_start"].iloc[0] else f"{rate} from {_quantity(t['tier_start'], unit)}")
    free = free_allowance(tiers)
    if free is not None:
        scope = " per project" if tiers["aggregation_level"].iloc[0] == "PROJECT" else ""
        interval = INTERVAL_WORDS.get(tiers["aggregation_interval"].iloc[0], "")
        rates[0] = f"{_free_quantity(free, unit)} free {interval}{scope}, then {rates[0]}"
    text = "; ".join(rates)
    if used:
        current = tiers[tiers["tier_start"] <= used].iloc[-1]
        cheaper = tiers[(tiers["tier_start"] > used) & (tiers["price_gbp"] < current["price_gbp"])]
        if current["price_gbp"] > 0 and not cheaper.empty and used >= cheaper["tier_start"].iloc[0] / 2:
            text += f" ({month_label} {_quantity(used, unit)} of {_quantity(cheaper['tier_start'].iloc[0], unit)})"
    return text


def _allowance_groups(rows: pd.DataFrame, tiers: pd.DataFrame) -> list[str]:
    """Allowances count per billing account, or per project where Google says so."""
    return ["account", "Project"] if tiers["aggregation_level"].iloc[0] == "PROJECT" else ["account"]


def month_usage(f: pd.DataFrame, prices: dict, start: date, end: date) -> dict[str, float]:
    """Per SKU: the most any one account (or project) used from `start` to `end` (a month, or this
    month so far), where its tiers count."""
    month = _between(f, start, end)
    out = {}
    for sku, rows in month.groupby("sku_id"):
        if sku in prices:
            out[sku] = float(rows.groupby(_allowance_groups(rows, prices[sku]))["units"].sum().max())
    return out


def allowance_table(f: pd.DataFrame, prices: dict, start: date, end: date) -> pd.DataFrame:
    """Every free allowance used from `start` to `end` (a month, or this month so far), per billing
    account (or project), most used first: 🟢 under 80%, 🟠 80% or more, 🔴 used up (with the day
    it ran out)."""
    rows_out = []
    for sku, rows in _between(f, start, end).groupby("sku_id"):
        tiers = prices.get(sku)
        free = free_allowance(tiers) if tiers is not None else None
        if free is None:
            continue
        if tiers["aggregation_interval"].iloc[0] == "DAILY":  # a daily allowance: its last day
            rows = rows[rows["day"] == rows["day"].max()]
        keys = _allowance_groups(rows, tiers)
        for key, group in rows.groupby(keys):
            used = float(group["units"].sum())
            if used <= 0:
                continue
            share = used / free
            if share >= 1:
                daily = group.groupby("day")["units"].sum().cumsum()
                status = f"🔴 Used up on {daily[daily >= free].index[0]:%-d %b}"
            else:
                status = f"{'🟠' if share >= ALLOWANCE_ORANGE else '🟢'} {share:.0%} used"
            key = key if isinstance(key, tuple) else (key,)
            interval = INTERVAL_WORDS.get(tiers["aggregation_interval"].iloc[0], "")
            rows_out.append({
                "Account": " · ".join(key),
                "API": group["API"].iloc[0], "SKU": group["SKU"].iloc[0],
                "Free allowance": f"{_free_quantity(free, tiers['unit'].iloc[0])} {interval}".strip(),
                "Used this month": _quantity(used, tiers["unit"].iloc[0]),
                "Used %": round(share * 100, 1),
                "Status": status,
            })
    table = pd.DataFrame(rows_out, columns=ALLOWANCE_COLUMNS)
    table["Used %"] = table["Used %"].astype(float)
    return table.sort_values(["Used %", "API", "SKU"], ascending=[False, True, True]).reset_index(drop=True)


def tiles(f: pd.DataFrame, today: date) -> dict:
    """This month so far, last month up to the same day, last month in full, and the biggest API."""
    month_start = today.replace(day=1)
    last_end = month_start - timedelta(days=1)
    last_start = last_end.replace(day=1)
    same_point = min(last_start + timedelta(days=today.day - 1), last_end)
    this_month = _between(f, month_start, today)
    mtd = float(this_month["cost_gbp"].sum())
    by_api = this_month.groupby("API")["cost_gbp"].sum()
    top = by_api.idxmax() if mtd > 0 else None
    return {
        "month_to_date": mtd,
        "last_month_to_date": float(_between(f, last_start, same_point)["cost_gbp"].sum()),
        "last_month": float(_between(f, last_start, last_end)["cost_gbp"].sum()),
        "last_month_name": last_start.strftime("%B"),
        "top_api": top,
        "top_share": float(by_api[top] / mtd) if top is not None else None,
    }


def chart_data(f: pd.DataFrame, split: str, window: Window, monthly: bool, top_n: int = 8):
    """Cost per day (or month) per split value. The `top_n` biggest values keep their own colour;
    the rest are summed as 'Everything else'. Returns the rows and the stack/legend order."""
    cols = SPLITS[split]
    current = _between(f, window.start, window.end).copy()
    current["group"] = current[cols].astype(str).agg(" · ".join, axis=1)
    totals = current.groupby("group")["cost_gbp"].sum().sort_values(ascending=False)
    keep = [g for g in totals.index[:top_n]]
    if len(totals) > top_n:
        current.loc[~current["group"].isin(keep), "group"] = EVERYTHING_ELSE
        keep.append(EVERYTHING_ELSE)
    current["period"] = current["day"].dt.to_period("M").dt.to_timestamp() if monthly else current["day"]
    data = current.groupby(["period", "group"], as_index=False)["cost_gbp"].sum().rename(columns={"cost_gbp": "cost"})
    data["stack"] = data["group"].map({g: i for i, g in enumerate(keep)})
    return data, keep


def freshness(f: pd.DataFrame, now: datetime) -> list[dict]:
    """Per billing account: the newest export time and how old it is (orange > 1 day, red > 2)."""
    out = []
    for (account, currency), rows in f.groupby(["account", "currency"]):
        last = rows["last_export"].max()
        hours = (pd.Timestamp(now) - last).total_seconds() / 3600
        out.append({"account": account, "currency": currency, "last_export": last, "hours": round(hours, 1),
                    "state": monitor_state(last, now, FRESH_ORANGE_HOURS, FRESH_RED_HOURS)})
    return out


def has_estimated_rates(f: pd.DataFrame, window: Window) -> bool:
    """True if any euro cost in the window was converted with a GBP rate from another day."""
    return bool(_between(f, window.start, window.end)["rate_estimated"].any())
