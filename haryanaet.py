import math
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

st.set_page_config(
    page_title="Haryana Evapotranspiration (ET₀) App",
    page_icon="🌾",
    layout="wide",
)

# -----------------------------------------------------------------------------
# Date -> SMW & FAO-56 Hargreaves–Samani ET0
# -----------------------------------------------------------------------------
def date_to_smw(dt) -> int:
    doy = int(pd.Timestamp(dt).dayofyear)
    return min(52, max(1, (doy - 1) // 7 + 1))


def smw_to_mid_doy(smw: int) -> int:
    return min(365, max(1, (int(smw) - 1) * 7 + 4))


def extraterrestrial_radiation_ra(lat_deg: float, doy: int) -> float:
    phi = math.radians(lat_deg)
    dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * doy / 365.0)
    delta = 0.409 * math.sin(2.0 * math.pi * doy / 365.0 - 1.39)
    ws_arg = max(-1.0, min(1.0, -math.tan(phi) * math.tan(delta)))
    ws = math.acos(ws_arg)
    gsc = 0.0820
    ra = (
        (24.0 * 60.0 / math.pi)
        * gsc
        * dr
        * (ws * math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta) * math.sin(ws))
    )
    return max(0.0, ra)


def hargreaves_et0(tmean: float, tmax: float, tmin: float, lat_deg: float, smw: int) -> float:
    if any(pd.isna(v) for v in (tmean, tmax, tmin, lat_deg)):
        return np.nan
    ra_mm = 0.408 * extraterrestrial_radiation_ra(float(lat_deg), smw_to_mid_doy(smw))
    tdiff = max(0.0, float(tmax) - float(tmin))
    return round(0.0023 * (float(tmean) + 17.8) * math.sqrt(tdiff) * ra_mm, 3)


# -----------------------------------------------------------------------------
# Cached Loaders
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading 30-year temperature Excel...")
def load_temp_excel(excel_path: str) -> pd.DataFrame:
    xls = pd.ExcelFile(excel_path)
    sheet = "Haryana_30yr_Temp_Horizontal_Ye" if "Haryana_30yr_Temp_Horizontal_Ye" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(excel_path, sheet_name=sheet)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]
    df["SMW"] = pd.to_numeric(df["SMW"], errors="coerce").astype("Int64")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["cell_id"] = df["cell_id"].astype(str)
    return df


@st.cache_data(show_spinner="Loading Haryana village shapefile...")
def load_vector(path_str: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path_str)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf


@st.cache_data(ttl=3600, show_spinner="Fetching 2026 temperature online...")
def fetch_online_2026_smw_temp(lat: float, lon: float, target_smw: int, end_date_str: str) -> dict:
    start_date = "2026-01-01"
    end_date = min(end_date_str, "2026-12-31")
    frames = []
    for url in (
        "https://archive-api.open-meteo.com/v1/archive",
        "https://api.open-meteo.com/v1/forecast",
    ):
        try:
            r = requests.get(
                url,
                params={
                    "latitude": round(lat, 4),
                    "longitude": round(lon, 4),
                    "start_date": start_date,
                    "end_date": end_date,
                    "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean",
                    "timezone": "Asia/Kolkata",
                },
                timeout=15,
            )
            if r.status_code == 200:
                daily = r.json().get("daily", {})
                if daily.get("time"):
                    d = pd.DataFrame(daily)
                    d["date"] = pd.to_datetime(d["time"])
                    d["SMW"] = d["date"].dt.dayofyear.apply(lambda doy: min(52, max(1, (int(doy) - 1) // 7 + 1)))
                    frames.append(d)
        except Exception:
            continue

    if not frames:
        return {"tmax": np.nan, "tmin": np.nan, "tmean": np.nan, "days": 0}

    combined = pd.concat(frames, ignore_index=True).drop_duplicates("time")
    sub = combined[combined["SMW"] == int(target_smw)]
    if sub.empty:
        sub = combined.tail(7)

    return {
        "tmax": float(sub["temperature_2m_max"].mean()),
        "tmin": float(sub["temperature_2m_min"].mean()),
        "tmean": float(sub["temperature_2m_mean"].mean()),
        "days": int(len(sub)),
    }


def find_col(columns: list[str], candidates: list[str]) -> str | None:
    upper_map = {c.upper(): c for c in columns}
    for cand in candidates:
        if cand.upper() in upper_map:
            return upper_map[cand.upper()]
    return None


# -----------------------------------------------------------------------------
# Sidebar Inputs
# -----------------------------------------------------------------------------
st.sidebar.title("🌾 ET₀ Controls")

excel_path = st.sidebar.text_input(
    "30-Year Excel File",
    value="Haryana_30yr_Temp_Horizontal_Years_2.xlsx"
    if Path("Haryana_30yr_Temp_Horizontal_Years_2.xlsx").exists()
    else "Haryana_30yr_Temp_Horizontal_Years.xlsx",
)

village_shp_path = st.sidebar.text_input(
    "NWIC Village Shapefile",
    value=r"D:\internship\haryana village boundary\vb_soi_hr.shp",
)

district_shp_path = st.sidebar.text_input(
    "District Backdrop Shapefile (06)",
    value=r"06\HARYANA_DISTRICT_BDY.shp",
)

selected_date = st.sidebar.date_input(
    "Select Date",
    value=pd.Timestamp("2026-12-27").date(),
    min_value=pd.Timestamp("1996-01-01").date(),
    max_value=pd.Timestamp("2026-12-31").date(),
)
smw = date_to_smw(selected_date)

level = st.sidebar.radio("Selection Level", ["Village", "Block / Sub-District", "District"])

if not Path(excel_path).exists():
    st.error(f"Excel file not found: `{excel_path}`")
    st.stop()

if not Path(village_shp_path).exists():
    st.error(f"Village shapefile not found: `{village_shp_path}`")
    st.stop()

df = load_temp_excel(excel_path)
gdf_vill = load_vector(village_shp_path)
gdf_dist = load_vector(district_shp_path) if Path(district_shp_path).exists() else None

vill_cols = [c for c in gdf_vill.columns if c != "geometry"]
vill_col = find_col(vill_cols, ["VILL_NAME", "VILLAGE", "RV_NAME", "NAME", "VT_NAME"]) or vill_cols[0]
block_col = find_col(vill_cols, ["SUB_DIST", "SUBDIVISIO", "BLOCK", "TEHSIL", "BLK_NAME"])
dist_col = find_col(vill_cols, ["DISTRICT", "DIST_NAME", "DT_NAME", "DISTRICT_N"])

# Searchable Village Selector (works in every level so user can always search a village)
st.sidebar.markdown("### 🔎 Search Village")
search_text = st.sidebar.text_input("Type village name", placeholder="e.g. Uchana, Karnal, Kalanaur")

vill_series = gdf_vill[vill_col].dropna().astype(str).str.strip()
if search_text.strip():
    filtered_villages = sorted(
        [v for v in vill_series.unique() if search_text.strip().lower() in v.lower()]
    )
else:
    filtered_villages = sorted(vill_series.unique().tolist())

if not filtered_villages:
    st.sidebar.warning("No matching village found in `vb_soi_hr.shp`.")
    selected_village = None
else:
    selected_village = st.sidebar.selectbox("Matching Villages", filtered_villages)

# Level-specific selector
selected_district = None
selected_block = None

if level == "District":
    if dist_col:
        dists = sorted(gdf_vill[dist_col].dropna().astype(str).str.strip().unique().tolist())
        selected_district = st.sidebar.selectbox("Select District", dists)
    else:
        st.error("No district column found in `vb_soi_hr.shp`.")
        st.stop()
elif level == "Block / Sub-District":
    if dist_col:
        dists = sorted(gdf_vill[dist_col].dropna().astype(str).str.strip().unique().tolist())
        selected_district = st.sidebar.selectbox("Filter by District", ["All"] + dists)
        sub_gdf = gdf_vill if selected_district == "All" else gdf_vill[gdf_vill[dist_col].astype(str).str.strip() == selected_district]
    else:
        sub_gdf = gdf_vill
    if block_col:
        blocks = sorted(sub_gdf[block_col].dropna().astype(str).str.strip().unique().tolist())
        selected_block = st.sidebar.selectbox("Select Block / Sub-District", blocks)
    else:
        st.error("No block/sub-district column found in `vb_soi_hr.shp`.")
        st.stop()

# -----------------------------------------------------------------------------
# Spatial Grid Mapping in EPSG:32643 (UTM 43N)
# -----------------------------------------------------------------------------
utm_crs = "EPSG:32643"
gdf_vill_utm = gdf_vill.to_crs(utm_crs)

grids_unique = df[["cell_id", "lat", "lon"]].drop_duplicates("cell_id").dropna().copy()
gdf_grids_utm = gpd.GeoDataFrame(
    grids_unique,
    geometry=gpd.points_from_xy(grids_unique["lon"], grids_unique["lat"]),
    crs="EPSG:4326",
).to_crs(utm_crs)

if level == "Village":
    if not selected_village:
        st.info("Type a village name in the sidebar to view its map and ET₀.")
        st.stop()
    target_gdf_utm = gdf_vill_utm[gdf_vill_utm[vill_col].astype(str).str.strip() == selected_village].copy()
    pts = target_gdf_utm.copy()
    pts["geometry"] = pts.geometry.centroid
    joined = gpd.sjoin_nearest(pts, gdf_grids_utm, how="left")
    matched_ids = joined["cell_id"].dropna().unique().tolist()
    place_label = f"{selected_village} (Village)"
    rule_label = "Nearest grid cell"
elif level == "Block / Sub-District":
    mask = gdf_vill_utm[block_col].astype(str).str.strip() == selected_block
    if selected_district and selected_district != "All" and dist_col:
        mask &= gdf_vill_utm[dist_col].astype(str).str.strip() == selected_district
    target_gdf_utm = gdf_vill_utm[mask].copy()
    block_poly = gpd.GeoDataFrame(geometry=[target_gdf_utm.unary_union], crs=utm_crs)
    joined = gpd.sjoin(block_poly, gdf_grids_utm, how="inner", predicate="contains")
    matched_ids = joined["cell_id"].dropna().unique().tolist()
    if not matched_ids:
        pts = block_poly.copy()
        pts["geometry"] = pts.geometry.centroid
        joined = gpd.sjoin_nearest(pts, gdf_grids_utm, how="left")
        matched_ids = joined["cell_id"].dropna().unique().tolist()
    place_label = f"{selected_block} (Block)"
    rule_label = "Average of all grid cells inside block"
else:
    target_gdf_utm = gdf_vill_utm[gdf_vill_utm[dist_col].astype(str).str.strip() == selected_district].copy()
    dist_poly = gpd.GeoDataFrame(geometry=[target_gdf_utm.unary_union], crs=utm_crs)
    joined = gpd.sjoin(dist_poly, gdf_grids_utm, how="inner", predicate="contains")
    matched_ids = joined["cell_id"].dropna().unique().tolist()
    if not matched_ids:
        pts = dist_poly.copy()
        pts["geometry"] = pts.geometry.centroid
        joined = gpd.sjoin_nearest(pts, gdf_grids_utm, how="left")
        matched_ids = joined["cell_id"].dropna().unique().tolist()
    place_label = f"{selected_district} (District)"
    rule_label = "Average of all grid cells inside district"

sub = df[(df["cell_id"].isin(matched_ids)) & (df["SMW"] == smw)]
if sub.empty:
    st.warning(f"No Excel rows matched **{place_label}** for SMW {smw}.")
    st.stop()

lat_mean = float(sub["lat"].mean())
lon_mean = float(sub["lon"].mean())

# 30-Year average temperatures
if {"temp 2m avr", "temp 2m max avg", "temp 2m min avg"}.issubset(sub.columns):
    t30_mean = float(sub["temp 2m avr"].mean())
    t30_max = float(sub["temp 2m max avg"].mean())
    t30_min = float(sub["temp 2m min avg"].mean())
else:
    yr_mean = [f"{y}_temperature_2m" for y in range(1996, 2026) if f"{y}_temperature_2m" in sub.columns]
    yr_max = [f"{y}_temperature_2m_max" for y in range(1996, 2026) if f"{y}_temperature_2m_max" in sub.columns]
    yr_min = [f"{y}_temperature_2m_min" for y in range(1996, 2026) if f"{y}_temperature_2m_min" in sub.columns]
    t30_mean = float(sub[yr_mean].mean(axis=1).mean())
    t30_max = float(sub[yr_max].mean(axis=1).mean())
    t30_min = float(sub[yr_min].mean(axis=1).mean())

et0_30yr = hargreaves_et0(t30_mean, t30_max, t30_min, lat_mean, smw)

# Searched village coordinates for map highlight
searched_gdf_ll = None
if selected_village:
    searched_gdf_ll = gdf_vill[gdf_vill[vill_col].astype(str).str.strip() == selected_village].to_crs("EPSG:4326")

online_lat = float(searched_gdf_ll.geometry.centroid.y.mean()) if (searched_gdf_ll is not None and not searched_gdf_ll.empty) else lat_mean
online_lon = float(searched_gdf_ll.geometry.centroid.x.mean()) if (searched_gdf_ll is not None and not searched_gdf_ll.empty) else lon_mean

online_2026 = fetch_online_2026_smw_temp(online_lat, online_lon, smw, str(selected_date))
et0_2026 = hargreaves_et0(online_2026["tmean"], online_2026["tmax"], online_2026["tmin"], online_lat, smw)

if not np.isnan(online_2026["tmean"]):
    t_comb_mean = (t30_mean + online_2026["tmean"]) / 2.0
    t_comb_max = (t30_max + online_2026["tmax"]) / 2.0
    t_comb_min = (t30_min + online_2026["tmin"]) / 2.0
    et0_comb = hargreaves_et0(t_comb_mean, t_comb_max, t_comb_min, lat_mean, smw)
else:
    et0_comb = et0_30yr

# -----------------------------------------------------------------------------
# Header & Top KPIs
# -----------------------------------------------------------------------------
st.title("🌾 Haryana Evapotranspiration (ET₀) Calculator")
st.caption(f"**{place_label}** · **Date:** {selected_date} (SMW {smw}) · **Grid Rule:** {rule_label}")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Combined ET₀ (30-Yr + 2026)", f"{et0_comb:.2f} mm/day")
k2.metric("30-Yr Avg ET₀ (1996–2025)", f"{et0_30yr:.2f} mm/day")
k3.metric("2026 Online ET₀", "N/A" if np.isnan(et0_2026) else f"{et0_2026:.2f} mm/day")
k4.metric("Weekly Combined ET₀", f"{et0_comb * 7:.2f} mm/week")

# -----------------------------------------------------------------------------
# Map (Left) + Clean Summary (Right, NO temperature table)
# -----------------------------------------------------------------------------
left, right = st.columns([1.45, 1])

with left:
    st.subheader("Haryana Map")
    target_ll = target_gdf_utm.to_crs("EPSG:4326")
    matched_grids_ll = grids_unique[grids_unique["cell_id"].isin(matched_ids)]

    fig, ax = plt.subplots(figsize=(8, 8))
    if gdf_dist is not None:
        gdf_dist.to_crs("EPSG:4326").plot(ax=ax, color="#f1f5f9", edgecolor="#64748b", linewidth=0.7)
    else:
        gdf_vill.to_crs("EPSG:4326").plot(ax=ax, color="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.2)

    target_ll.plot(ax=ax, color="#f59e0b", edgecolor="#9a3412", linewidth=1.6, alpha=0.8)

    if not matched_grids_ll.empty:
        ax.scatter(
            matched_grids_ll["lon"],
            matched_grids_ll["lat"],
            color="#1d4ed8",
            s=36 if level == "Village" else 14,
            zorder=4,
        )

    handles = [
        Patch(facecolor="#f1f5f9", edgecolor="#64748b", label="Haryana Boundary"),
        Patch(facecolor="#f59e0b", edgecolor="#9a3412", label=f"Selected {level}"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1d4ed8", markersize=7, label="Mapped Grids"),
    ]

    if searched_gdf_ll is not None and not searched_gdf_ll.empty:
        searched_gdf_ll.plot(ax=ax, color="#dc2626", edgecolor="#450a0a", linewidth=1.8, zorder=5)
        vx = float(searched_gdf_ll.geometry.centroid.x.mean())
        vy = float(searched_gdf_ll.geometry.centroid.y.mean())
        ax.scatter([vx], [vy], marker="*", s=240, color="#fef08a", edgecolor="#991b1b", linewidth=1.0, zorder=6)
        ax.annotate(selected_village, (vx, vy), xytext=(6, 6), textcoords="offset points", fontsize=9, fontweight="bold", color="#7f1d1d")
        handles.append(
            plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#fef08a", markeredgecolor="#991b1b", markersize=12, label=f"Village: {selected_village}")
        )

    ax.set_title(f"{place_label} — SMW {smw}", fontsize=13)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(handles=handles, loc="lower left")
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    st.pyplot(fig)

with right:
    st.subheader("Summary")
    st.json(
        {
            "Selected Place": place_label,
            "Searched Village": selected_village or "None",
            "Date": str(selected_date),
            "SMW": smw,
            "Mapped Grid Cells": len(matched_ids),
            "30-Yr Avg Temp (°C)": round(t30_mean, 2),
            "2026 Online Temp (°C)": None if np.isnan(online_2026["tmean"]) else round(online_2026["tmean"], 2),
            "2026 Days Averaged": online_2026["days"],
            "ET₀ 30-Yr (mm/day)": et0_30yr,
            "ET₀ 2026 (mm/day)": None if np.isnan(et0_2026) else et0_2026,
            "ET₀ Combined (mm/day)": et0_comb,
        }
    )