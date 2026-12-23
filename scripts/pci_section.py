"""PCI (ASTM D6433) per sample unit for the traditional (LiDAR MMS + expert) and the AI workflow.

Both workflows are rated on the SAME sample units (the LiDAR360 sample units: SampleUnit*.shp of LiDAR360 v6 / LiMMP,
or DamageBlock.shp of LiDAR360 v8), with the same deduct curves (panodamage.pci), so the PCI difference comes only
from the damages each workflow found.

Inputs
  --units        LiDAR360 sample units (field PCI = the PCI computed by LiDAR360)
  --distress     LiDAR360 distresses of the traditional workflow (v6: Distress Type; v8: Damage Type) with
                 Severity, Length
  --ai           damages_clean.geojson of the AI workflow written by export_dp_damages.py
Outputs (--out-dir)
  pci_units.csv / pci_units.geojson   one row per sample unit: PCI from LiDAR360, PCI of the LiDAR distresses with
                                      this code, AI PCI (--ai-severity) and the AI band (all low ... all high), the
                                      4-class condition of each (0-40 more degraded, 40-65 degraded,
                                      65-80 moderate, 80-100 good)
  pci_ai.gpkg                         GeoPackage for the digital twin: layer pci_units (as pci_units.geojson) and
                                      layer ai_damages (the AI damages of --ai); EPSG of the sample units
  pci_details.json                    every deduct value and CDV iteration
  pci_summary.json                    section means (area weighted) and agreement
  limmp_check.csv                     (LiDAR360 v6 only) LiMMP's own deduct values through our CDV step

Cracks: --crack-curve long_trans (default) rates every crack, whatever its type, by its LENGTH on the
longitudinal & transverse curve: one crack class, only the severity matters (as in LiDAR360 v8, which stores all
cracks as "Crack"). --crack-curve by_type keeps the ASTM split (alligator by area) where the type is known.

Severity
  * traditional: the expert's severity; "None" is left out (--none-severity ignore, as LiDAR360) or counted.
  * AI: --ai-severity measured uses the severity of every AI crack measured by crack_severity.py from the
    crack width in the full-resolution panoramas (ASTM: < 10 mm low, 10-75 mm medium, > 75 mm high); cracks it
    could not measure, potholes and patches get --ai-unmeasured (default medium). --ai-severity low/medium/high (default medium)
    gives every AI damage the same severity. The output also gives the AI PCI with every AI damage low and every
    AI damage high: the range the severity can move the AI PCI.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from panodamage import pci  # noqa: E402

# LiMMP distress code (DS List = code * 10 + severity 1/2/3) -> our distress key
LIMMP_CODE = {8: "alligator", 9: "long_trans", 14: "long_trans", 4: "pothole", 15: "patching"}
CRACK_TYPES = {"Alligator Cracking": "alligator", "Longitudinal Cracking": "long_trans",
               "Transverse Cracking": "long_trans", "Crack": "long_trans"}
OTHER_TYPES = {"pothole": "pothole", "patching": "patching", "repair": "patching"}
SEV = {1: "low", 2: "medium", 3: "high"}


def _read(path: str) -> gpd.GeoDataFrame:
    # normpath: GDAL misreads //server/share paths with brackets in them; \\server\share works
    return gpd.read_file(os.path.normpath(path))


def _clean(g: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    g = g.copy()
    g["geometry"] = shapely.make_valid(shapely.force_2d(g.geometry.values))
    return g


def _split(v):
    return [x for x in str(v).strip("|").split("|") if x not in ("", "nan", "None")]


def unit_table(units: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    cols = list(units.columns)
    u = units.rename(columns={"PCI": "pci_lidar360"})
    if "Sample Uni" in cols:                          # LiDAR360 v6 (LiMMP): road line + unit number
        road = [i for i, c in enumerate(cols) if c.startswith("Road Line")][0]   # two "Road Line" fields
        u["road_line"] = units.iloc[:, road].astype(int).values
        u["unit"] = units["Sample Uni"].astype(int).values
        u["unit_id"] = [f"L{r}-U{n}" for r, n in zip(u.road_line, u.unit)]
    else:                                             # LiDAR360 v8: DamageBlock, in order along the road
        u["road_line"] = units["Road FID"].astype(int).values if "Road FID" in cols else 1
        u["unit"] = np.arange(1, len(u) + 1)
        u["unit_id"] = [f"U{n}" for n in u.unit]
    u["area_m2"] = u.geometry.area
    return u


def quantities(units: gpd.GeoDataFrame, dam: gpd.GeoDataFrame) -> list:
    """{(distress, severity): quantity} per unit. dam needs columns distress, severity, length_m, area_m2.
    Length and area are shared by area fraction; a pothole counts once (or its ``count``), in the unit holding its
    centroid."""
    out = [defaultdict(float) for _ in range(len(units))]
    if dam.empty:
        return out
    tree = shapely.STRtree(units.geometry.values)
    for _, d in dam.iterrows():
        g = d.geometry
        if g is None or g.is_empty or not isinstance(d.severity, str):
            continue
        if d.distress == "pothole":
            c = g.representative_point()
            for i in tree.query(c, predicate="intersects"):
                n = d.get("count")                        # wider than 750 mm: area / 0.5 m2 (panodamage/potholes.py)
                out[i][("pothole", d.severity)] += float(n) if isinstance(n, (int, float)) and n > 0 else 1.0
                break
            continue
        a = g.area
        for i in tree.query(g, predicate="intersects"):
            f = units.geometry.values[i].intersection(g).area / a if a > 0 else 0.0
            if f <= 0:
                continue
            unit = pci.DISTRESSES[d.distress][1]
            out[i][(d.distress, d.severity)] += f * (d.length_m if unit == "m" else d.area_m2)
    return out


def traditional(path: str, none_severity: str, crack_curve: str) -> gpd.GeoDataFrame:
    d = _clean(_read(path))
    tcol = "Distress T" if "Distress T" in d.columns else "Damage Typ"
    t = d[tcol].astype(str).str.strip()
    crack = t.map(CRACK_TYPES)
    if crack_curve != "by_type":
        crack = crack.where(crack.isna(), crack_curve)
    d["distress"] = crack.fillna(t.str.lower().map(OTHER_TYPES))
    sev = d["Severity"].astype(str).str.strip().str.lower()
    sev = sev.where(sev.isin(pci.SEVERITIES), None if none_severity == "ignore" else none_severity)
    d["severity"] = sev
    d["length_m"], d["area_m2"] = d["Length"].astype(float), d.geometry.area
    return d[d.distress.notna()]


def ai(path: str, severity: str, crack_curve: str, fallback: str = "medium") -> gpd.GeoDataFrame:
    d = _clean(_read(path))
    alg = "alligator" if crack_curve == "by_type" else crack_curve
    d["distress"] = d["group"].map({"linear": crack_curve if crack_curve != "by_type" else "long_trans",
                                    "alligator": alg, "pothole": "pothole"})
    d = d[d.distress.notna()].copy()
    if severity == "measured":
        own = d["severity"] if "severity" in d.columns else pd.Series(None, index=d.index)
        own = own.where(own.isin(pci.SEVERITIES), None)
        d["severity"] = own.fillna(fallback)
    else:
        d["severity"] = severity
    d["area_m2"] = d.geometry.area
    return d


def rate(units, qty):
    res = [pci.compute_pci(q, a) for q, a in zip(qty, units.area_m2)]
    return [r.pci for r in res], res


def limmp_check(units: gpd.GeoDataFrame) -> pd.DataFrame:
    """LiMMP deduct values -> our CDV step; and LiMMP densities -> our deduct curves."""
    rows = []
    for _, u in units.iterrows():
        dvs = [float(x) for x in _split(u["DV List"])]
        ds = [int(x) for x in _split(u["DS List"])]
        dens = [float(x) for x in _split(u["Density Li"])]
        ours_dv = []
        for code, de in zip(ds, dens):
            k = LIMMP_CODE.get(code // 10)
            ours_dv.append(pci.deduct_value(k, SEV[code % 10], de) if k else float("nan"))
        p_cdv, _, _ = pci.pci_from_deducts(dvs)
        rows.append(dict(unit_id=u.unit_id, pci_lidar360=round(u.pci_lidar360, 2), tdv_limmp=round(sum(dvs), 2),
                         pci_from_limmp_dv=round(p_cdv, 2), ds=" ".join(map(str, ds)),
                         dv_limmp=" ".join(f"{x:.1f}" for x in dvs), dv_ours=" ".join(f"{x:.1f}" for x in ours_dv)))
    return pd.DataFrame(rows)


def write_gpkg(path, units_gdf, ai_path):
    """One GeoPackage with the PCI per sample unit and the AI damages, in the CRS of the sample units."""
    import geopandas as gpd
    if os.path.exists(path):
        os.remove(path)                                  # rewrite, never append to an old run
    units_gdf.to_file(path, layer="pci_units", driver="GPKG")
    dmg = gpd.read_file(ai_path)
    if len(dmg):
        if dmg.crs is None:
            dmg = dmg.set_crs(units_gdf.crs)
        elif units_gdf.crs is not None and dmg.crs != units_gdf.crs:
            dmg = dmg.to_crs(units_gdf.crs)
        for c in dmg.columns:                            # GPKG fields: no lists / dicts
            if c != "geometry" and dmg[c].map(lambda v: isinstance(v, (list, dict))).any():
                dmg[c] = dmg[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
        dmg.to_file(path, layer="ai_damages", driver="GPKG")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", required=True)
    ap.add_argument("--distress", required=True)
    ap.add_argument("--ai", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--none-severity", default="ignore", choices=["ignore", "low", "medium", "high"])
    ap.add_argument("--ai-severity", default="medium", choices=["measured", *pci.SEVERITIES])
    ap.add_argument("--ai-unmeasured", default="medium", choices=list(pci.SEVERITIES),
                    help="severity of AI damages without a measured one (with --ai-severity measured)")
    ap.add_argument("--crack-curve", default="long_trans", choices=["long_trans", "alligator", "by_type"])
    ap.add_argument("--curves", help="JSON with replacement deduct / CDV curves (see panodamage.pci.load_curves)")
    a = ap.parse_args(argv)
    if a.curves:
        pci.load_curves(a.curves)
    os.makedirs(a.out_dir, exist_ok=True)
    units = unit_table(_clean(_read(a.units)))
    q_t = quantities(units, traditional(a.distress, a.none_severity, a.crack_curve))
    units["pci_lidar_astm"], res_t = rate(units, q_t)
    res_ai = {}
    for sev in pci.SEVERITIES:
        units[f"pci_ai_{sev}"], res_ai[sev] = rate(units, quantities(units, ai(a.ai, sev, a.crack_curve)))
    if a.ai_severity == "measured":
        units["pci_ai"], res_ai["measured"] = rate(units, quantities(units, ai(a.ai, "measured", a.crack_curve, a.ai_unmeasured)))
    else:
        units["pci_ai"] = units[f"pci_ai_{a.ai_severity}"]
    for c in ("pci_lidar360", "pci_lidar_astm", "pci_ai"):
        units["class_" + c[4:]] = [pci.condition_class(p) for p in units[c]]
    keep = ["unit_id", "road_line", "unit", "area_m2", "pci_lidar360", "class_lidar360", "pci_lidar_astm",
            "class_lidar_astm", "pci_ai", "class_ai", "pci_ai_low", "pci_ai_medium", "pci_ai_high", "geometry"]
    out = units[keep].copy()
    for c in keep:
        if c.startswith("pci") or c == "area_m2":
            out[c] = out[c].astype(float).round(2)
    out.drop(columns="geometry").to_csv(os.path.join(a.out_dir, "pci_units.csv"), index=False)
    out.to_file(os.path.join(a.out_dir, "pci_units.geojson"), driver="GeoJSON")
    write_gpkg(os.path.join(a.out_dir, "pci_ai.gpkg"), out, a.ai)
    det = {u: {"lidar": rt.as_dict(), "ai": {s: res_ai[s][i].as_dict() for s in res_ai}}
           for i, (u, rt) in enumerate(zip(units.unit_id, res_t))}
    meta = dict(standard="ASTM D6433 (asphalt roads, metric)", none_severity=a.none_severity,
                ai_severity=a.ai_severity, ai_unmeasured=a.ai_unmeasured, crack_curve=a.crack_curve, curve_sources=pci.CURVE_SOURCES,
                classes="0-40 more degraded, 40-65 degraded, 65-80 moderate, 80-100 good")
    with open(os.path.join(a.out_dir, "pci_details.json"), "w", encoding="utf-8") as f:
        json.dump(dict(meta=meta, units=det), f, indent=1)
    if "DV List" in units.columns:
        limmp_check(units).to_csv(os.path.join(a.out_dir, "limmp_check.csv"), index=False)
    w = units.area_m2.values
    cols = ("pci_lidar360", "pci_lidar_astm", "pci_ai", "pci_ai_low", "pci_ai_medium", "pci_ai_high")
    summ = {"area_weighted_mean": {c: round(float(np.average(units[c], weights=w)), 1) for c in cols}}
    full = (units.area_m2 >= 0.8 * units.area_m2.max()).values      # whole sample units only
    for ref in ("pci_lidar360", "pci_lidar_astm"):
        for c in ("pci_ai", "pci_ai_low", "pci_ai_medium", "pci_ai_high"):
            e = (units[c] - units[ref])[full]
            summ[f"{c}_vs_{ref}"] = dict(bias=round(float(e.mean()), 1), mae=round(float(e.abs().mean()), 1),
                                         same_class=int((units[c].map(pci.condition_class)
                                                         == units[ref].map(pci.condition_class))[full].sum()))
    summ["units_whole"], summ["units"] = int(full.sum()), len(units)
    with open(os.path.join(a.out_dir, "pci_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1)
    print(out.drop(columns="geometry").to_string(index=False))
    print(json.dumps(summ["area_weighted_mean"]))


if __name__ == "__main__":
    main()
