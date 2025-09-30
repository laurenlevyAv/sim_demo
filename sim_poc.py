import os
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import config_data_loader as cdl


@dataclass
class SimConfig:
    T: int
    order_cycle: int
    replications: int
    random_seed: int | None
    emergency_orders: bool
    cv: float


def _lognormal_factors(cv: float, size: Tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    if cv <= 0:
        return np.ones(size)
    sigma2 = math.log(1.0 + cv * cv)
    mu = -0.5 * sigma2  # so that E[factor] = 1
    sigma = math.sqrt(sigma2)
    return rng.lognormal(mean=mu, sigma=sigma, size=size)


def _project_future_forecast(df: pd.DataFrame, T: int) -> pd.DataFrame:
    """Project historical FP forecasts into the next T months using a simple carry-forward average."""

    routing_df = cdl.build_fulfillment_routing()
    fallback_entities = sorted(routing_df["legal_entity"].unique()) if not routing_df.empty else []

    if df.empty:
        records = []
        for e in fallback_entities:
            for m in range(1, T + 1):
                records.append(
                    {
                        "legal_entity": e,
                        "product_number": "UNKNOWN",
                        "month": m,
                        "forecast_qty": 0.0,
                    }
                )
        return pd.DataFrame(records)

    grouped = (
        df.groupby(["legal_entity", "product_number"], as_index=False)["forecast_qty"].mean()
    )

    records: List[dict] = []
    for row in grouped.itertuples(index=False):
        for m in range(1, T + 1):
            records.append(
                {
                    "legal_entity": row.legal_entity,
                    "product_number": row.product_number,
                    "month": m,
                    "forecast_qty": float(row.forecast_qty),
                }
            )

    projected = pd.DataFrame(records)

    if fallback_entities:
        known_entities = set(projected["legal_entity"].unique())
        missing = [e for e in fallback_entities if e not in known_entities]
        if missing:
            filler = []
            for e in missing:
                for m in range(1, T + 1):
                    filler.append(
                        {
                            "legal_entity": e,
                            "product_number": "UNKNOWN",
                            "month": m,
                            "forecast_qty": 0.0,
                        }
                    )
            projected = pd.concat([projected, pd.DataFrame(filler)], ignore_index=True)

    return projected


def _prepare_baseline(T: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = cdl.load_forecast()

    # Apply scenario multipliers to historical baseline before projection
    sc = cdl.CONFIG.get("scenario_controls", {}) or {}
    global_pct = sc.get("global_pct", 0) or 0
    per_entity_pct = (sc.get("per_entity_pct", {}) or {})

    if not hist.empty:
        hist["forecast_qty"] = hist["forecast_qty"] * (1.0 + global_pct / 100.0)
        hist["mult"] = hist["legal_entity"].map(lambda e: 1.0 + (per_entity_pct.get(e, 0) or 0) / 100.0)
        hist["forecast_qty"] = hist["forecast_qty"] * hist["mult"]
    else:
        hist = hist.copy()

    projected = _project_future_forecast(hist, T)

    # Aggregate to entity x month FP demand baseline
    agg = projected.groupby(["legal_entity", "month"], as_index=False)["forecast_qty"].sum()

    entities = sorted(agg["legal_entity"].unique())
    routing_df = cdl.build_fulfillment_routing()
    fallback_entities = sorted(routing_df["legal_entity"].unique()) if not routing_df.empty else []
    all_entities = sorted(set(entities).union(fallback_entities))

    if not all_entities:
        return (
            pd.DataFrame({"legal_entity": [], "month": [], "forecast_qty": []}),
            projected,
        )

    complete = (
        pd.MultiIndex.from_product([all_entities, list(range(1, T + 1))], names=["legal_entity", "month"])
        .to_frame(index=False)
        .merge(agg, on=["legal_entity", "month"], how="left")
        .fillna({"forecast_qty": 0.0})
    )

    return complete, projected


def _compute_ss(baseline: pd.DataFrame, T: int, horizon: int = 6) -> pd.DataFrame:
    # For each entity and month m, SS = sum of next `horizon` months' demand
    baseline = baseline.sort_values(["legal_entity", "month"]).reset_index(drop=True)
    ss_rows = []
    for le, g in baseline.groupby("legal_entity"):
        demand = g.set_index("month")["forecast_qty"].reindex(range(1, T + 1), fill_value=0.0)
        for m in range(1, T + 1):
            ss = demand.loc[m + 1 : min(T, m + horizon)].sum()  # next months only
            ss_rows.append({"legal_entity": le, "month": m, "ss_units": float(ss)})
    return pd.DataFrame(ss_rows)


def _dp_per_fp_ratio() -> float:
    try:
        bom = cdl.load_bom()
        if len(bom) == 0:
            return 1.0
        r = float(bom["qty_per_fp"].astype(float).mean())
        return r if r > 0 else 1.0
    except Exception:
        return 1.0


def _opening_fp_by_entity() -> Dict[str, float]:
    try:
        inv = cdl.inventsum_to_opening()
        fp = inv.groupby("legal_entity")["on_hand_fp"].sum().to_dict()
        return {str(k): float(v) for k, v in fp.items()}
    except Exception:
        return {}


def _opening_dp_by_site() -> Dict[str, float]:
    try:
        inv = cdl.inventsum_to_opening()
        dp = inv.groupby("legal_entity")["on_hand_dp_packager"].sum()
        packager_map = _packager_by_entity()
        site_qty: Dict[str, float] = {}
        for le, qty in dp.items():
            site = packager_map.get(le, le)
            site_qty[site] = site_qty.get(site, 0.0) + float(qty)
        return site_qty
    except Exception:
        return {}


def _opening_orders_by_site(cfg: SimConfig) -> Dict[str, List[tuple[float, int]]]:
    open_df = cdl.load_open_orders()
    if open_df.empty:
        return {}

    packager_map = _packager_by_entity()

    records: Dict[str, List[tuple[float, int]]] = {}

    for row in open_df.itertuples(index=False):
        item = getattr(row, "itemid", "")
        remain = float(getattr(row, "remain_qty", 0.0))
        if remain <= 0:
            continue
        site = packager_map.get(getattr(row, "legal_entity", ""), getattr(row, "legal_entity", ""))
        if not item.upper().startswith("DP"):
            continue

        # Determine months to arrival
        delivery_candidate = None
        if hasattr(row, "delivery_date") and pd.notna(row.delivery_date):
            delivery_candidate = row.delivery_date
        elif hasattr(row, "confirmed_delivery") and pd.notna(row.confirmed_delivery):
            delivery_candidate = row.confirmed_delivery

        if delivery_candidate is not None:
            try:
                delivery = pd.to_datetime(delivery_candidate)
                # Month buckets: assume Month 1 corresponds to next calendar month
                today = pd.Timestamp.today().normalize()
                months_ahead = max(0, (delivery.year - today.year) * 12 + (delivery.month - today.month))
            except Exception:
                months_ahead = cfg.T // 4
        else:
            months_ahead = cfg.T // 4

        arrival_month = min(cfg.T, 1 + months_ahead)
        records.setdefault(site, []).append((remain, arrival_month))

    return records


def _packager_by_entity() -> Dict[str, str]:
    return cdl.CONFIG.get(
        "entity_packager_map", {"US": "US", "CA": "US", "NL": "NL", "JP": "JP"}
    )


def _fulfilled_from_df() -> pd.DataFrame:
    return cdl.build_fulfillment_routing()


def _dp_lt_by_site() -> Dict[str, int]:
    # Resolve DP lead time per packager/site; assume entities served by a site share supplier choice
    dp_source = cdl.build_dp_source_by_entity()
    packager_map = _packager_by_entity()
    suppliers = cdl.CONFIG.get("suppliers", {})
    lt_by_site: Dict[str, int] = {}
    for entity, supplier_key in dp_source.items():
        site = packager_map.get(entity, entity)
        sdef = suppliers.get(supplier_key, {})
        lt = int(sdef.get("dp_lead_time_months", sdef.get("lead_time_months", 4)))
        lt_by_site[site] = lt  # will overwrite with same value across entities served by same site
    return lt_by_site


def _sim_one_rep(cfg: SimConfig, baseline: pd.DataFrame, ss_df: pd.DataFrame, rng: np.random.Generator) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    T, order_cycle = cfg.T, cfg.order_cycle
    entities = sorted(baseline["legal_entity"].unique())
    fulfilled_from = _fulfilled_from_df()
    fulfill_map = {r.legal_entity: r.fulfilled_from for r in fulfilled_from.itertuples(index=False)}
    sites = sorted(set(fulfill_map.values()))
    dp_lt = _dp_lt_by_site()
    dp_per_fp = _dp_per_fp_ratio()

    # Demand matrix (stochastic)
    base_mat = (
        baseline.pivot(index="legal_entity", columns="month", values="forecast_qty")
        .reindex(index=entities, columns=range(1, T + 1), fill_value=0.0)
    )
    noise = _lognormal_factors(cfg.cv, size=base_mat.shape, rng=rng)
    demand = (base_mat.values * noise)
    demand = pd.DataFrame(demand, index=entities, columns=range(1, T + 1))

    # Safety stock per entity per month (based on baseline, not stochastic)
    ss_mat = ss_df.pivot(index="legal_entity", columns="month", values="ss_units").reindex(index=entities)

    # Opening FP inventory per entity
    fp_onhand = {e: 0.0 for e in entities}
    fp_opening = _opening_fp_by_entity()
    for e in entities:
        fp_onhand[e] = float(fp_opening.get(e, 0.0))

    # DP pipeline per site: arrival_month -> dp_units
    dp_pipeline: Dict[str, Dict[int, float]] = {s: {} for s in sites}

    # Seed pipeline with opening DP stock (arrival month 1)
    opening_dp = _opening_dp_by_site()
    for s, qty in opening_dp.items():
        dp_pipeline.setdefault(s, {})
        dp_pipeline[s][1] = dp_pipeline[s].get(1, 0.0) + float(qty)

    # Seed pipeline with open DP orders (arrival month based on delivery dates if provided)
    opening_orders = _opening_orders_by_site(cfg)
    for s, entries in opening_orders.items():
        dp_pipeline.setdefault(s, {})
        for qty, arrive_month in entries:
            dp_pipeline[s][arrive_month] = dp_pipeline[s].get(arrive_month, 0.0) + float(qty)

    # Backlog per entity (FIFO entries with qty and age months)
    backlog: Dict[str, List[Dict[str, float]]] = {e: [] for e in entities}

    # Metrics collectors (monthly)
    monthly_rows: List[dict] = []
    # Fulfillment events for lead-time KPIs
    fulfill_events: List[dict] = []
    # DP order events
    order_events: List[dict] = []

    def _order_month(m: int) -> bool:
        return (m - 1) % order_cycle == 0

    for m in range(1, T + 1):
        # DP arrivals -> produce FP and create FP pools per site
        fp_pool_by_site: Dict[str, float] = {s: 0.0 for s in sites}
        for s in sites:
            arrivals = float(dp_pipeline[s].pop(m, 0.0))
            fp_pool_by_site[s] += arrivals / max(dp_per_fp, 1e-9)

        # 1) First, clear backlog using on-hand FP (FIFO)
        for e in entities:
            if fp_onhand[e] <= 0 or not backlog[e]:
                continue
            remaining = fp_onhand[e]
            new_entries: List[Dict[str, float]] = []
            for entry in backlog[e]:
                if remaining <= 0:
                    new_entries.append(entry)
                    continue
                take = min(remaining, entry.get("qty", 0.0))
                remaining -= take
                left = entry.get("qty", 0.0) - take
                if take > 1e-9:
                    fulfill_events.append({
                        "month": m,
                        "legal_entity": e,
                        "qty": float(take),
                        "lead_time_months": float(entry.get("age", 0.0)),
                    })
                if left > 1e-9:
                    new_entries.append({"qty": left, "age": entry.get("age", 0.0)})
            fp_onhand[e] = remaining
            backlog[e] = new_entries

        # 2) Use FP pools to reduce backlog across entities by site (proportional allocation)
        for s in sites:
            pool = fp_pool_by_site[s]
            if pool <= 0:
                continue
            e_list = [e for e in entities if fulfill_map.get(e, e) == s]
            total_backlog = 0.0
            for e in e_list:
                total_backlog += sum(ent.get("qty", 0.0) for ent in backlog[e])
            allocated = 0.0
            if total_backlog > 0:
                for e in e_list:
                    e_backlog = sum(ent.get("qty", 0.0) for ent in backlog[e])
                    if e_backlog <= 0:
                        continue
                    share = pool * (e_backlog / total_backlog)
                    remain = share
                    new_entries: List[Dict[str, float]] = []
                    taken = 0.0
                    for ent in backlog[e]:
                        if remain <= 0:
                            new_entries.append(ent)
                            continue
                        take = min(remain, ent.get("qty", 0.0))
                        remain -= take
                        taken += take
                        left = ent.get("qty", 0.0) - take
                        if take > 1e-9:
                            fulfill_events.append({
                                "month": m,
                                "legal_entity": e,
                                "qty": float(take),
                                "lead_time_months": float(ent.get("age", 0.0)),
                            })
                        if left > 1e-9:
                            new_entries.append({"qty": left, "age": ent.get("age", 0.0)})
                    backlog[e] = new_entries
                    allocated += taken
                fp_pool_by_site[s] = max(pool - allocated, 0.0)

        # 3) Serve current month demand using on-hand first
        leftover_by_entity: Dict[str, float] = {}
        served_current_from_onhand: Dict[str, float] = {}
        for e in entities:
            d = float(demand.loc[e, m])
            served = min(fp_onhand[e], d)
            fp_onhand[e] -= served
            served_current_from_onhand[e] = served
            if served > 1e-9:
                fulfill_events.append({
                    "month": m,
                    "legal_entity": e,
                    "qty": float(served),
                    "lead_time_months": 0.0,
                })
            leftover_by_entity[e] = d - served

        # 4) Allocate any remaining FP pools to cover current demand leftovers per site proportionally
        for s in sites:
            # Entities served by this site
            e_list = [e for e in entities if fulfill_map.get(e, e) == s]
            total_left = sum(leftover_by_entity[e] for e in e_list)
            pool = fp_pool_by_site[s]
            allocated_sum = 0.0
            if total_left > 0 and pool > 0:
                for e in e_list:
                    share = pool * (leftover_by_entity[e] / total_left)
                    alloc = min(share, leftover_by_entity[e])
                    leftover_by_entity[e] -= alloc
                    fp_onhand[e] += alloc  # allocated FP arrives then is consumed below immediately
                    allocated_sum += alloc
            fp_pool_by_site[s] = max(pool - allocated_sum, 0.0)

        # 5) Consume allocated arrivals against current demand immediately and add any shortfall to backlog
        in_month_fill_rate: Dict[str, float] = {}
        for e in entities:
            d = float(demand.loc[e, m])
            already_served = served_current_from_onhand[e]
            additional_served = min(fp_onhand[e], d - already_served)
            fp_onhand[e] -= additional_served
            if additional_served > 1e-9:
                fulfill_events.append({
                    "month": m,
                    "legal_entity": e,
                    "qty": float(additional_served),
                    "lead_time_months": 0.0,
                })
            shortfall = max(d - already_served - additional_served, 0.0)
            if shortfall > 1e-9:
                backlog[e].append({"qty": float(shortfall), "age": 0.0})
            in_month_fill_rate[e] = 1.0 if d <= 0 else (d - shortfall) / d

        # 6) Allocate remaining FP pools to replenish on-hand towards SS (optional buffer)
        for s in sites:
            pool = fp_pool_by_site[s]
            if pool <= 0:
                continue
            e_list = [e for e in entities if fulfill_map.get(e, e) == s]
            # SS for month m (based on baseline)
            ss_gap = {e: max(float(ss_mat.loc[e, m]) - fp_onhand[e], 0.0) for e in e_list}
            total_gap = sum(ss_gap.values())
            if total_gap > 0:
                for e in e_list:
                    add = pool * (ss_gap[e] / total_gap)
                    fp_onhand[e] += add
                fp_pool_by_site[s] = 0.0
            else:
                # No gaps; park remaining at the first entity
                if e_list:
                    fp_onhand[e_list[0]] += pool
                fp_pool_by_site[s] = 0.0

        # 7) Age backlog entries by one month
        for e in entities:
            if backlog[e]:
                for ent in backlog[e]:
                    ent["age"] = ent.get("age", 0.0) + 1.0

        # Record monthly metrics
        for e in entities:
            d = float(demand.loc[e, m])
            served = d  # MTO: demand will eventually be served; in-month fill measured separately
            dos_months = 0.0
            next_month_d = float(demand.loc[e, m + 1]) if m < T else float(demand.loc[e, m])
            if next_month_d > 0:
                dos_months = fp_onhand[e] / next_month_d
            backlog_units = sum(ent.get("qty", 0.0) for ent in backlog[e])
            backlog_over_6m = sum(ent.get("qty", 0.0) for ent in backlog[e] if ent.get("age", 0.0) >= 6.0)
            monthly_rows.append(
                {
                    "replication": -1,  # fill later
                    "month": m,
                    "legal_entity": e,
                    "demand": d,
                    "served": served,
                    "in_month_fill_rate": float(in_month_fill_rate[e]),
                    "csl_hit": int(in_month_fill_rate[e] >= 0.999999),
                    "backlog_eom": float(backlog_units),
                    "backlog_over_6m": float(backlog_over_6m),
                    "on_hand_eom": fp_onhand[e],
                    "below_ss": int(fp_onhand[e] < float(ss_mat.loc[e, m])),
                    "dos_days": dos_months * 30.0,
                }
            )

        # Place quarterly DP orders: cover next 3 months; add separate SS order if on-hand < SS
        if _order_month(m):
            for s in sites:
                e_list = [e for e in entities if fulfill_map.get(e, e) == s]
                # Demand horizon uses baseline (not stochastic) for stability of policy
                next3 = 0.0
                for h in range(1, 4):
                    if m + h <= T:
                        next3 += float(
                            baseline.loc[baseline["month"].eq(m + h) & baseline["legal_entity"].isin(e_list),
                                        "forecast_qty"].sum()
                        )
                # DP pipeline outstanding units for this site
                pipeline_total = float(sum(q for mm, q in dp_pipeline[s].items() if mm > m))
                # Separate SS order if on-hand is below SS at this cycle
                ss_total = float(ss_df.loc[ss_df["month"].eq(m) & ss_df["legal_entity"].isin(e_list), "ss_units"].sum())
                onhand_fp_total = float(sum(fp_onhand[e] for e in e_list))
                ss_order_fp = max(ss_total - onhand_fp_total, 0.0)
                dp_needed_units = dp_per_fp * (next3 + ss_order_fp)
                dp_order = max(math.ceil(dp_needed_units - pipeline_total), 0)

                if dp_order > 0:
                    lt = int(dp_lt.get(s, 6))
                    arrive_m = m + lt
                    dp_pipeline[s][arrive_m] = dp_pipeline[s].get(arrive_m, 0.0) + dp_order
                else:
                    lt = int(dp_lt.get(s, 6))
                    arrive_m = m + lt

                order_events.append(
                    {
                        "month": m,
                        "site": s,
                        "entities": ",".join(sorted(e_list)),
                        "dp_order_units": float(dp_order),
                        "dp_needed_units": float(dp_needed_units),
                        "fp_demand_cover": float(next3),
                        "fp_ss_order": float(ss_order_fp),
                        "dp_pipeline_before": float(pipeline_total),
                        "arrival_month": arrive_m,
                        "lead_time_months": lt,
                    }
                )

    # Build DataFrames and mark replication placeholder to be set by caller
    monthly_df = pd.DataFrame(monthly_rows)
    events_df = pd.DataFrame(fulfill_events)
    orders_df = pd.DataFrame(order_events)
    return monthly_df, fulfilled_from, events_df, orders_df


def run_sim(outdir: str = "outputs") -> Dict[str, pd.DataFrame]:
    os.makedirs(outdir, exist_ok=True)
    cfg = SimConfig(
        T=int(cdl.CONFIG.get("time_horizon_months", 12)),
        order_cycle=int(cdl.CONFIG.get("order_cycle_months", 3)),
        replications=int(cdl.CONFIG.get("replications", 100)),
        random_seed=cdl.CONFIG.get("random_seed", None),
        emergency_orders=bool(((cdl.CONFIG.get("scenario_controls", {}) or {}).get("emergency_orders", False))),
        cv=float(((cdl.CONFIG.get("demand_noise", {}) or {}).get("cv", 0.0))),
    )

    baseline, projected_forecast = _prepare_baseline(cfg.T)
    ss_df = _compute_ss(baseline, cfg.T, horizon=6)

    rng = np.random.default_rng(cfg.random_seed)

    all_monthly = []
    all_events = []
    all_orders = []
    for r in range(cfg.replications):
        rep_seed = None if cfg.random_seed is None else int(cfg.random_seed) + r
        rep_rng = np.random.default_rng(rep_seed)
        mdf, routing_df, ev, orders = _sim_one_rep(cfg, baseline, ss_df, rep_rng)
        mdf["replication"] = r
        all_monthly.append(mdf)
        if not ev.empty:
            ev["replication"] = r
            all_events.append(ev)
        if not orders.empty:
            orders["replication"] = r
            all_orders.append(orders)

    monthly = pd.concat(all_monthly, ignore_index=True)
    events = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame(columns=["replication","month","legal_entity","qty","lead_time_months"])
    orders_df = pd.concat(all_orders, ignore_index=True) if all_orders else pd.DataFrame(columns=["replication","month","site","entities","dp_order_units","dp_needed_units","fp_demand_cover","fp_ss_order","dp_pipeline_before","arrival_month","lead_time_months"])

    # Summary per entity across reps
    def _ci95(series: pd.Series) -> Tuple[float, float]:
        m = series.mean()
        s = series.std(ddof=1)
        n = len(series)
        if n <= 1:
            return (m, m)
        half = 1.96 * s / math.sqrt(n)
        return (m - half, m + half)

    # CSL per entity: fraction of months with 100% in-month fill
    csl_by_rep = (
        monthly.groupby(["replication", "legal_entity"])["csl_hit"].mean().reset_index(name="csl")
    )
    csl_summary = csl_by_rep.groupby("legal_entity")["csl"].agg(["mean", "std", "count"]).reset_index()
    ci_csl = csl_by_rep.groupby("legal_entity")["csl"].apply(_ci95).apply(pd.Series)
    ci_csl.columns = ["ci_low", "ci_high"]
    csl_summary = csl_summary.merge(ci_csl, on="legal_entity", how="left")

    # In-month fill rate per entity per rep
    fr_by_rep = monthly.groupby(["replication", "legal_entity"]) ["in_month_fill_rate"].mean().reset_index(name="fill_rate")
    fr_summary = fr_by_rep.groupby("legal_entity")["fill_rate"].agg(["mean", "std", "count"]).reset_index()
    ci_fr = fr_by_rep.groupby("legal_entity")["fill_rate"].apply(_ci95).apply(pd.Series)
    ci_fr.columns = ["ci_low", "ci_high"]
    fr_summary = fr_summary.merge(ci_fr, on="legal_entity", how="left")

    # SS compliance rate per entity (percent time below SS)
    below_rate = monthly.assign(below=monthly["below_ss"].astype(int)).groupby(["replication", "legal_entity"]) ["below"].mean().reset_index(name="below_rate")
    below_summary = below_rate.groupby("legal_entity")["below_rate"].agg(["mean"]).reset_index().rename(columns={"mean": "pct_time_below_ss"})

    # Average DoS days per entity
    dos_summary = monthly.groupby("legal_entity")["dos_days"].mean().reset_index(name="avg_dos_days")

    # Average backlog older than 6 months
    over6_by_rep = monthly.groupby(["replication", "legal_entity"]) ["backlog_over_6m"].mean().reset_index(name="backlog_over_6m")
    over6_summary = over6_by_rep.groupby("legal_entity")["backlog_over_6m"].agg(["mean"]).reset_index().rename(columns={"mean": "avg_backlog_over_6m_units"})

    # On-time KPI (<=6 months) and mean lead time per entity
    if not events.empty:
        tmp_ev = events.copy()
        tmp_ev["on_time_qty"] = np.where(tmp_ev["lead_time_months"] <= 6.0, tmp_ev["qty"], 0.0)
        tmp_ev["qty_times_lt"] = tmp_ev["lead_time_months"] * tmp_ev["qty"]

        by_rep = tmp_ev.groupby(["replication", "legal_entity"], as_index=False).agg(
            total_qty=("qty", "sum"),
            on_time_qty=("on_time_qty", "sum"),
            qty_times_lt=("qty_times_lt", "sum"),
        )
        by_rep["on_time_rate"] = np.where(
            by_rep["total_qty"] > 0,
            by_rep["on_time_qty"] / by_rep["total_qty"],
            np.nan,
        )
        by_rep["mean_lead_time"] = np.where(
            by_rep["total_qty"] > 0,
            by_rep["qty_times_lt"] / by_rep["total_qty"],
            np.nan,
        )

        ontime_summary = (
            by_rep.groupby("legal_entity")["on_time_rate"].agg(["mean", "std", "count"]).reset_index().rename(columns={"mean": "on_time_mean"})
        )
        ci_on = by_rep.groupby("legal_entity")["on_time_rate"].apply(_ci95).apply(pd.Series)
        ci_on.columns = ["ci_low", "ci_high"]
        ontime_summary = ontime_summary.merge(ci_on, on="legal_entity", how="left")

        lt_summary = (
            by_rep.groupby("legal_entity")["mean_lead_time"].mean().reset_index(name="mean_lead_time")
        )
    else:
        ontime_summary = pd.DataFrame(columns=["legal_entity", "on_time_mean", "std", "count", "ci_low", "ci_high"])
        lt_summary = pd.DataFrame(columns=["legal_entity", "mean_lead_time", "std", "count"])

    summary = (
        csl_summary[["legal_entity", "mean", "ci_low", "ci_high"]].rename(columns={"mean": "csl_mean", "ci_low": "csl_ci_low", "ci_high": "csl_ci_high"})
        .merge(fr_summary[["legal_entity", "mean", "ci_low", "ci_high"]].rename(columns={"mean": "fill_rate_mean", "ci_low": "fill_rate_ci_low", "ci_high": "fill_rate_ci_high"}), on="legal_entity")
        .merge(below_summary, on="legal_entity")
        .merge(dos_summary, on="legal_entity")
        .merge(over6_summary, on="legal_entity")
        .merge(ontime_summary[["legal_entity", "on_time_mean", "ci_low", "ci_high"]].rename(columns={"ci_low": "on_time_ci_low", "ci_high": "on_time_ci_high"}), on="legal_entity", how="left")
        .merge(lt_summary[["legal_entity", "mean_lead_time"]], on="legal_entity", how="left")
    )

    # Export canonical inputs and outputs
    projected_forecast.to_csv(os.path.join(outdir, "demand_baseline.csv"), index=False)

    cdl.build_lead_times().to_csv(os.path.join(outdir, "lead_times.csv"), index=False)
    cdl.build_fulfillment_routing().to_csv(os.path.join(outdir, "routing.csv"), index=False)
    cdl.build_costs().to_csv(os.path.join(outdir, "costs.csv"), index=False)

    # Opening inventory export (aggregated)
    try:
        inv_open = cdl.inventsum_to_opening()
        # Aggregate to per-entity on_hand_fp
        fp_agg = inv_open.groupby("legal_entity")["on_hand_fp"].sum().reset_index(name="on_hand_fp")
        # Approximate on_hand_dp_packager per packager site = sum of DP under that legal entity
        dp_agg = inv_open.groupby("legal_entity")["on_hand_dp_packager"].sum().reset_index(name="on_hand_dp_packager")
        opening = (
            fp_agg.merge(dp_agg, on="legal_entity", how="outer").fillna(0.0)
        )
        opening.insert(0, "month0", 0)
        opening.to_csv(os.path.join(outdir, "inventory_opening.csv"), index=False)
    except Exception:
        pass

    monthly.to_csv(os.path.join(outdir, "kpi_monthly.csv"), index=False)
    if not events.empty:
        events.to_csv(os.path.join(outdir, "lead_time_events.csv"), index=False)
    if not orders_df.empty:
        orders_df.to_csv(os.path.join(outdir, "orders.csv"), index=False)
    summary.to_csv(os.path.join(outdir, "kpi_summary.csv"), index=False)

    return {
        "monthly": monthly,
        "summary": summary,
        "events": events,
        "orders": orders_df,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run POC monthly inventory simulation")
    parser.add_argument("--outdir", default="outputs", help="Output folder for CSVs")
    parser.add_argument("--runs", type=int, default=None, help="Override number of replications")
    args = parser.parse_args()

    if args.runs is not None:
        cdl.CONFIG["replications"] = int(args.runs)

    run_sim(outdir=args.outdir)
