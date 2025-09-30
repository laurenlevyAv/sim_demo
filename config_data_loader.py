import pandas as pd
import numpy as np
import yaml


# Central config loader (tolerates missing/empty file)
def _load_config(path: str = "config.yaml") -> dict:
    try:
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
    except FileNotFoundError:
        data = {}
    return data


CONFIG = _load_config()


# Map ERP legal entity codes to friendly names (edit if needed)
ENTITY_MAP = {"0001": "JP", "0068": "NL", "0038": "CA", "0029": "US"}


def load_forecast(path: str = "cleanforecast.csv") -> pd.DataFrame:
    df = pd.read_csv(path)

    # Convert forecast date to month index (1-12)
    df["month"] = pd.to_datetime(df["kkc_forecastdate"]).dt.month

    # Map columns
    df = df.rename(
        columns={
            "itemid": "product_number",
            "Sum of kkc_forecastquantity": "forecast_qty",
            "dataareaid": "entity_code",
        }
    )

    # Normalize entity codes (zero-pad) before mapping
    df["entity_code"] = df["entity_code"].astype(str).str.zfill(4)

    # Translate ERP entity codes to friendly names
    df["legal_entity"] = df["entity_code"].map(ENTITY_MAP)
    df["legal_entity"] = df["legal_entity"].fillna(df["entity_code"])

    return df[["month", "legal_entity", "product_number", "forecast_qty"]]


def load_suppliers(cfg=None) -> dict:
    if cfg is None:
        cfg = CONFIG.get("suppliers", {})
    return cfg


def load_routing(cfg=None) -> dict:
    if cfg is None:
        cfg = CONFIG.get("routing", {})
    return cfg


def load_bom(path: str = "bom.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    # Map legacy columns if present; if already canonical, rename is a no-op
    bom = df.rename(
        columns={
            "ParentItem": "fp_item",
            "ComponentItem": "dp_item",
            "QtyPerParent": "qty_per_fp",
        }
    )
    # Only keep relevant columns
    return bom[["fp_item", "dp_item", "qty_per_fp"]]


def inventsum_to_opening(path: str = "inventsum.csv", as_of_date: str = "2025-09-01") -> pd.DataFrame:
    df = pd.read_csv(path)

    # Resolve quantity column (support several header variants)
    qty_col = None
    for candidate in [
        "availphysical",
        "AvailPhysical",
        "AvailablePhysical",
        "availablephysical",
        "quantity",
        "qty",
    ]:
        if candidate in df.columns:
            qty_col = candidate
            break
    if qty_col is None:
        raise ValueError("inventsum.csv must contain an available quantity column (e.g., 'availphysical')")

    df[qty_col] = pd.to_numeric(df[qty_col], errors="coerce").fillna(0.0)

    # Determine legal entity
    if "dataareaid" in df.columns:
        df["entity_code"] = df["dataareaid"].astype(str).str.zfill(4)
        df["legal_entity"] = df["entity_code"].map(ENTITY_MAP).fillna(df["entity_code"])
    elif "legal_entity" in df.columns:
        df["legal_entity"] = df["legal_entity"].astype(str)
    else:
        site_map = CONFIG.get("site_entity_map", {})
        if not site_map:
            site_map = {
                "US01": "US",
                "CA01": "CA",
                "NL01": "NL",
                "JP01": "JP",
            }
        df["legal_entity"] = df.get("inventsiteid", "UNKNOWN").astype(str).map(site_map).fillna(df.get("inventsiteid", "UNKNOWN"))

    if "inventsiteid" not in df.columns:
        df["inventsiteid"] = "SITE_UNKNOWN"
    if "inventlocationid" not in df.columns:
        df["inventlocationid"] = "LOC_UNKNOWN"

    grouped = (
        df.groupby(["legal_entity", "inventsiteid", "inventlocationid", "itemid"], as_index=False)[qty_col]
        .sum()
        .rename(columns={qty_col: "on_hand_qty"})
    )

    grouped["on_hand_fp"] = grouped.apply(
        lambda r: r["on_hand_qty"] if str(r["itemid"]).upper().startswith("FP") else 0.0,
        axis=1,
    )
    grouped["on_hand_dp_packager"] = grouped.apply(
        lambda r: r["on_hand_qty"] if str(r["itemid"]).upper().startswith("DP") else 0.0,
        axis=1,
    )

    grouped["as_of_date"] = as_of_date

    return grouped[
        [
            "legal_entity",
            "inventsiteid",
            "inventlocationid",
            "itemid",
            "on_hand_qty",
            "on_hand_fp",
            "on_hand_dp_packager",
            "as_of_date",
        ]
    ]


# ----------------------------
# Supplier parameterization
# ----------------------------

def get_us_supplier_option(cfg=None) -> str:
    if cfg is None:
        cfg = CONFIG
    return cfg.get("us_supplier", "NL_KKS_Patheon")


def build_dp_source_by_entity(cfg=None) -> dict:
    if cfg is None:
        cfg = CONFIG
    # Defaults per finalized design
    mapping = {
        "US": "NL_KKS_Patheon",
        "CA": "NL_KKS_Patheon",
        "NL": "NL_KKS_Patheon",
        "JP": "JP_KKC_Toyobo",
    }
    # Apply US toggle
    mapping["US"] = get_us_supplier_option(cfg)
    # If CA sources via US consolidation, mirror US choice unless disabled
    if cfg.get("tie_ca_to_us_supplier", True):
        mapping["CA"] = mapping["US"]
    # Allow explicit overrides
    overrides = (cfg.get("dp_source_overrides") or {})
    mapping.update(overrides)
    return mapping


def build_fulfillment_routing(cfg=None) -> pd.DataFrame:
    if cfg is None:
        cfg = CONFIG
    # Default routing: CA fulfilled from US; others self
    fulfilled = {"US": "US", "CA": "US", "NL": "NL", "JP": "JP"}
    # Merge optional config override: routing.fulfilled_from: {LE: WH}
    fulfilled.update((cfg.get("routing") or {}).get("fulfilled_from", {}))
    df = pd.DataFrame([{"legal_entity": le, "fulfilled_from": wh} for le, wh in fulfilled.items()])
    return df[["legal_entity", "fulfilled_from"]]


def build_lead_times(cfg=None) -> pd.DataFrame:
    if cfg is None:
        cfg = CONFIG
    suppliers = cfg.get("suppliers", {})
    dp_source = build_dp_source_by_entity(cfg)
    entity_packager = cfg.get("entity_packager_map", {"US": "US", "CA": "US", "NL": "NL", "JP": "JP"})

    rows = []
    # DP: supplier -> packager
    for entity, supplier_key in dp_source.items():
        packager_site = entity_packager.get(entity, entity)
        sdef = suppliers.get(supplier_key, {})
        lt_dp = sdef.get("dp_lead_time_months", sdef.get("lead_time_months", 4))
        rows.append(
            {
                "from_node": f"SUPPLIER_{supplier_key}",
                "to_node": f"PACKAGER_{packager_site}",
                "product_type": "DP",
                "lt_months": lt_dp,
            }
        )

    # FP: packager -> destination warehouse
    routing_df = build_fulfillment_routing(cfg)
    for _, r in routing_df.iterrows():
        entity = r["legal_entity"]
        dest_wh = r["fulfilled_from"]
        packager_site = entity_packager.get(entity, entity)
        fp_lt = (cfg.get("packagers", {}).get(packager_site, {}) or {}).get("fp_lead_time_months", 2)
        rows.append(
            {
                "from_node": f"PACKAGER_{packager_site}",
                "to_node": f"WH_{dest_wh}",
                "product_type": "FP",
                "lt_months": fp_lt,
            }
        )

    return pd.DataFrame(rows)[["from_node", "to_node", "product_type", "lt_months"]]


def build_costs(cfg=None) -> pd.DataFrame:
    if cfg is None:
        cfg = CONFIG
    suppliers = cfg.get("suppliers", {})
    dp_source = build_dp_source_by_entity(cfg)
    rows = []
    for entity, supplier_key in dp_source.items():
        sdef = suppliers.get(supplier_key, {})
        unit_cost = sdef.get("dp_cost_per_unit", sdef.get("unit_cost", np.nan))
        rows.append(
            {
                "legal_entity": entity,
                "supplier": supplier_key,
                "product_type": "DP",
                "unit_cost": unit_cost,
            }
        )
    return pd.DataFrame(rows)[["legal_entity", "supplier", "product_type", "unit_cost"]]


def load_open_orders(path: str = "orders_opening.csv") -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame(columns=["legal_entity", "itemid", "remain_qty", "delivery_date"])

    rename_map = {
        "dataareaid": "legal_entity",
        "itemid": "itemid",
        "Sum of remainpurchphysical": "remain_qty",
        "remainpurchphysical": "remain_qty",
        "Sum of purchqty": "ordered_qty",
        "deliverydate": "delivery_date",
        "confirmeddlv": "confirmed_delivery",
        "DeliveryDate": "delivery_date",
    }
    df = df.rename(columns=rename_map)

    required = ["legal_entity", "itemid", "remain_qty"]
    for col in required:
        if col not in df.columns:
            return pd.DataFrame(columns=["legal_entity", "itemid", "remain_qty", "delivery_date"])

    df["legal_entity"] = df["legal_entity"].astype(str).str.zfill(4)
    df["legal_entity"] = df["legal_entity"].map(ENTITY_MAP).fillna(df["legal_entity"])
    df["remain_qty"] = pd.to_numeric(df["remain_qty"], errors="coerce").fillna(0.0)
    if "delivery_date" in df.columns:
        df["delivery_date"] = pd.to_datetime(df["delivery_date"], errors="coerce")
    if "confirmed_delivery" in df.columns:
        df["confirmed_delivery"] = pd.to_datetime(df["confirmed_delivery"], errors="coerce")

    cols = ["legal_entity", "itemid", "remain_qty"]
    if "delivery_date" in df.columns:
        cols.append("delivery_date")
    if "confirmed_delivery" in df.columns:
        cols.append("confirmed_delivery")
    return df[cols]
