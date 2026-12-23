"""Alternative PCI figures (traditional LiDAR360 vs AI) to choose a style for the paper.

Usage:
    python scripts/pci_styles.py outputs/final/section2 [--out-dir .../figures/pci_options]

Writes optA_dumbbell.png, optB_ribbon.png, optC_unit_map.png, optD_gauges.png, optE_agreement.png.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Polygon as MPoly, Wedge  # noqa: E402

CLASSES = [(0, 40, "More degraded", "#d7301f"), (40, 65, "Degraded", "#f28e2b"),
           (65, 80, "Moderate", "#f2cf3a"), (80, 100, "Good", "#2e9e4f")]
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
LIDAR_C, AI_C = "#33415c", "#2a9d8f"   # the two workflows (identity, not class)


def pci_class(v):
    for lo, hi, name, col in CLASSES:
        if v < hi or hi == 100:
            if v >= lo:
                return name, col
    return CLASSES[-1][2], CLASSES[-1][3]


def legend_handles():
    return [Patch(facecolor=c, edgecolor="none", label=f"{n} ({lo}-{hi})") for lo, hi, n, c in CLASSES]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def load(sec: Path):
    rows = list(csv.DictReader(open(sec / "pci/pci_units.csv", encoding="utf-8")))
    units = [r["unit_id"] for r in rows]
    area = np.array([float(r["area_m2"]) for r in rows])
    lid = np.array([float(r["pci_lidar360"]) for r in rows])
    ai = np.array([float(r["pci_ai"]) for r in rows])
    lo = np.array([float(r["pci_ai_low"]) for r in rows])
    hi = np.array([float(r["pci_ai_high"]) for r in rows])
    geo = json.loads((sec / "pci/pci_units.geojson").read_text(encoding="utf-8"))
    polys = {f["properties"]["unit_id"]: np.array(f["geometry"]["coordinates"][0])[:, :2] for f in geo["features"]}
    return units, area, lid, ai, lo, hi, polys


def bands(ax, horizontal=True, alpha=0.13):
    for lo, hi, _, c in CLASSES:
        (ax.axvspan if horizontal else ax.axhspan)(lo, hi, color=c, alpha=alpha, lw=0)


# --- A: dumbbell -----------------------------------------------------------------------------
def opt_a(d, out):
    units, area, lid, ai, *_ = d
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bands(ax)
    y = np.arange(len(units))[::-1]
    for yi, a, b in zip(y, lid, ai):
        ax.plot([a, b], [yi, yi], color="#b5b5b5", lw=2, zorder=2, solid_capstyle="round")
    for vals, col, mk, name in ((lid, LIDAR_C, "o", "Traditional (LiDAR360)"), (ai, AI_C, "D", "AI (panoramas + YOLO)")):
        ax.scatter(vals, y, s=70, color=col, marker=mk, edgecolor="white", lw=1.5, zorder=3, label=name)
    for yi, a, b in zip(y, lid, ai):
        ax.text(max(a, b) + 2, yi, f"{b - a:+.1f}", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(y, [f"{u}" + (" (53 m²)" if ar < 100 else "") for u, ar in zip(units, area)])
    ax.set_xlim(0, 100)
    ax.set_xlabel("PCI (ASTM D6433)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_title("PCI per sample unit: traditional vs AI", loc="left", fontsize=12, color=INK)
    l1 = ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.add_artist(l1)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "optA_dumbbell.png")
    plt.close(fig)


# --- B: linear-referenced ribbon -------------------------------------------------------------
def opt_b(d, out):
    units, area, lid, ai, *_ = d
    length = area / 7.5   # unit width 7.5 m (225 m² = 30 m)
    x0 = np.concatenate([[0], np.cumsum(length)[:-1]])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    rows = [("Traditional\n(LiDAR360)", lid, 1.15), ("AI\n(panoramas)", ai, 0.0)]
    for name, vals, yb in rows:
        for xs, w, v in zip(x0, length, vals):
            cname, col = pci_class(v)
            ax.add_patch(plt.Rectangle((xs + 0.6, yb), w - 1.2, 0.9, color=col, lw=0))
            ax.text(xs + w / 2, yb + 0.45, f"{v:.0f}", ha="center", va="center", fontsize=11, color=INK, weight="bold")
        ax.text(-3, yb + 0.45, name, ha="right", va="center", fontsize=9.5, color=INK)
    for xs, w, u in zip(x0, length, units):
        ax.text(xs + w / 2, 2.2, u, ha="center", va="bottom", fontsize=9, color=MUTED)
        dv = ai[units.index(u)] - lid[units.index(u)]
        ax.text(xs + w / 2, -0.35, f"Δ {dv:+.1f}", ha="center", va="top", fontsize=8.5, color=MUTED)
    ax.set_xlim(-40, x0[-1] + length[-1] + 2)
    ax.set_ylim(-0.9, 2.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(0, 201, 25))
    ax.set_xlabel("Chainage along section 2 (m)")
    ax.set_title("PCI along the road: each block is one sample unit", loc="left", fontsize=12, color=INK)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "optB_ribbon.png")
    plt.close(fig)


# --- C: unit polygons on the map, side by side ------------------------------------------------
def unit_map(sec: Path, out_png: Path) -> None:
    """The paper's PCI figure: the sample units on the road, traditional above AI, coloured by class."""
    style()
    opt_c(load(Path(sec)), None, Path(sec), out_png)


def opt_c(d, out, sec, out_png=None):
    units, area, lid, ai, lo, hi, polys = d
    allp = np.vstack(list(polys.values()))
    c0 = allp.mean(0)
    u_, s_, vt = np.linalg.svd(allp - c0, full_matrices=False)
    ang = np.arctan2(vt[0, 1], vt[0, 0])
    R = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
    rot = lambda p: (p - c0) @ R.T  # noqa: E731
    dam = {}
    for w in ("traditional", "ai"):
        g = json.loads((sec / f"damages/{w}/damages_clean.geojson").read_text(encoding="utf-8"))
        dam[w] = [rot(np.array(f["geometry"]["coordinates"][0])[:, :2]) for f in g["features"]]
    span = np.ptp(rot(allp)[:, 0])
    sep = "\n" if np.median([np.ptp(rot(p)[:, 0]) for p in polys.values()]) < 0.1 * span else "  "   # long section: two lines
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.4), sharex=True, sharey=True)
    for ax, (title, vals, w) in zip(axes, (("Traditional (LiDAR MMS + LiDAR360)", lid, "traditional"),
                                           ("AI (panoramas + YOLO, ASTM D6433)", ai, "ai"))):
        for u, v in zip(units, vals):
            p = rot(polys[u])
            ax.add_patch(MPoly(p, closed=True, facecolor=pci_class(v)[1], edgecolor="white", lw=2, alpha=0.85))
            cx, cy = p.mean(0)
            ax.text(cx, p[:, 1].max() + 1.5, f"{u}{sep}{v:.1f}", ha="center", va="bottom", fontsize=9, color=INK, weight="bold")
        for p in dam[w]:
            ax.add_patch(MPoly(p, closed=True, facecolor="none", edgecolor=INK, lw=0.5, alpha=0.6))
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=24)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.autoscale_view()
    fig.suptitle("PCI per sample unit on the road (damage outlines in black)", x=0.02, ha="left", fontsize=12, color=INK)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out_png or out / "optC_unit_map.png")
    plt.close(fig)


# --- severity of every crack on the road, traditional above AI ----------------------------------------------------
SEV_COL = {"low": "#9ecae1", "medium": "#3182bd", "high": "#08306b"}   # one hue, light -> dark = more severe


def severity_map(sec: Path, out_png: Path) -> None:
    """Every crack filled by its severity (expert above, AI below), on the sample units."""
    style()
    sec = Path(sec)
    units, area, lid, ai, lo, hi, polys = load(sec)
    allp = np.vstack(list(polys.values()))
    c0 = allp.mean(0)
    _, _, vt = np.linalg.svd(allp - c0, full_matrices=False)
    ang = np.arctan2(vt[0, 1], vt[0, 0])
    R = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
    rot = lambda p: (p - c0) @ R.T  # noqa: E731
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, sharey=True)
    titles = {"traditional": "Traditional (LiDAR MMS + expert severity)",
              "ai": "AI (panoramas + YOLO, severity measured by the AI workflow)"}
    for ax, w in zip(axes, ("traditional", "ai")):
        for u in units:
            p = rot(polys[u])
            ax.add_patch(MPoly(p, closed=True, facecolor="#ececec", edgecolor="white", lw=2))
            ax.text(p[:, 0].mean(), p[:, 1].max() + 1.5, u, ha="center", va="bottom", fontsize=9, color=MUTED)
        g = json.loads((sec / f"damages/{w}/damages_clean.geojson").read_text(encoding="utf-8"))
        tot = {k: [0, 0.0] for k in SEV_COL}
        feats = sorted([f for f in g["features"] if f["properties"].get("group") in ("linear", "alligator")],
                       key=lambda f: ("low", "medium", "high", None).index(f["properties"].get("severity")))
        for f in feats:
            sev = f["properties"].get("severity")
            col = SEV_COL.get(sev, "#bdbdbd")
            geom = f["geometry"]
            rings = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [q[0] for q in geom["coordinates"]]
            for ring in rings:
                ax.add_patch(MPoly(rot(np.array(ring)[:, :2]), closed=True, facecolor=col, edgecolor="#1b1b1b",
                                   lw=0.25, alpha=0.95))
            if sev in tot:
                tot[sev][0] += 1
                tot[sev][1] += float(f["properties"].get("length_m") or 0)
        summary = "   ".join(f"{k} {n} ({m:.0f} m)" for k, (n, m) in tot.items())
        ax.set_title(f"{titles[w]}\n{summary}", loc="left", fontsize=10, color=INK, pad=24)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.autoscale_view()
    fig.suptitle("Crack severity on the road (ASTM D6433)", x=0.02, ha="left", fontsize=12, color=INK)
    h = [Patch(facecolor=c, edgecolor="#1b1b1b", lw=0.4, label=k.capitalize()) for k, c in SEV_COL.items()]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=9, title="Crack severity",
               title_fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(out_png)
    plt.close(fig)


# --- D: gauges + unit bars --------------------------------------------------------------------
def gauge(ax, value, title, col):
    for lo, hi, _, c in CLASSES:
        ax.add_patch(Wedge((0, 0), 1, 180 - hi * 1.8, 180 - lo * 1.8, width=0.28, color=c, lw=0))
        ax.add_patch(Wedge((0, 0), 1.0, 180 - hi * 1.8, 180 - hi * 1.8 + 0.6, width=0.28, color="white"))
    a = np.deg2rad(180 - value * 1.8)
    ax.plot([0, 0.78 * np.cos(a)], [0, 0.78 * np.sin(a)], color=INK, lw=3, solid_capstyle="round")
    ax.add_patch(plt.Circle((0, 0), 0.06, color=INK))
    ax.text(0, -0.25, f"{value:.1f}", ha="center", fontsize=22, weight="bold", color=INK)
    ax.text(0, -0.48, pci_class(value)[0], ha="center", fontsize=10, color=MUTED)
    ax.text(0, 1.12, title, ha="center", fontsize=11, color=col, weight="bold")
    for t in (0, 40, 65, 80, 100):
        a = np.deg2rad(180 - t * 1.8)
        ax.text(1.12 * np.cos(a), 1.12 * np.sin(a), str(t), ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.6, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def opt_d(d, out):
    units, area, lid, ai, *_ = d
    ml, ma = np.average(lid, weights=area), np.average(ai, weights=area)
    fig = plt.figure(figsize=(10, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    gauge(fig.add_subplot(gs[0, 0]), ml, "Traditional (LiDAR360)", LIDAR_C)
    gauge(fig.add_subplot(gs[0, 1]), ma, "AI (panoramas)", AI_C)
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(len(units))
    w = 0.36
    for off, vals, col in ((-w / 2, lid, LIDAR_C), (w / 2, ai, AI_C)):
        ax.bar(x + off, vals, w - 0.04, color=[pci_class(v)[1] for v in vals], edgecolor=col, lw=1.6)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, units)
    ax.set_ylim(0, 100)
    ax.set_ylabel("PCI")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    h = [Patch(facecolor="white", edgecolor=LIDAR_C, lw=1.6, label="Traditional (left bar)"),
         Patch(facecolor="white", edgecolor=AI_C, lw=1.6, label="AI (right bar)")] + legend_handles()
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Section 2 PCI (area-weighted mean) and per sample unit", x=0.02, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "optD_gauges.png")
    plt.close(fig)


# --- E: agreement plot ------------------------------------------------------------------------
def opt_e(d, out):
    units, area, lid, ai, lo, hi, _ = d
    fig, ax = plt.subplots(figsize=(6, 6))
    for lo_, hi_, _, c in CLASSES:   # diagonal squares: both workflows give the same class
        ax.add_patch(plt.Rectangle((lo_, lo_), hi_ - lo_, hi_ - lo_, color=c, alpha=0.25, lw=0))
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls="--")
    ax.fill_between([0, 100], [-10, 90], [10, 110], color="#9a9a9a", alpha=0.10, lw=0)
    ax.vlines(lid, lo, hi, color="#c7c7c7", lw=1.2, zorder=2)
    ax.scatter(lid, ai, s=area / 2.2, color=[pci_class(v)[1] for v in ai], edgecolor=INK, lw=0.8, zorder=3)
    for u, a, b in zip(units, lid, ai):
        ax.annotate(u, (a, b), xytext=(6, 4), textcoords="offset points", fontsize=8.5, color=INK)
    whole = area > 100
    diff = (ai - lid)[whole]
    same = sum(pci_class(a)[0] == pci_class(b)[0] for a, b in zip(lid[whole], ai[whole]))
    txt = f"whole units ({whole.sum()})\nbias {diff.mean():+.1f}\nMAE {abs(diff).mean():.1f}\nsame class {same}/{whole.sum()}"
    ax.text(3, 97, txt, va="top", fontsize=9, color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.set_xlabel("PCI traditional (LiDAR360)")
    ax.set_ylabel("PCI AI (ASTM D6433)")
    ax.set_title("Agreement per sample unit", loc="left", fontsize=12, color=INK)
    fig.text(0.02, 0.01, "Coloured squares: same class in both. Grey band: ±10 PCI.\n"
             "Whisker: AI PCI with all damages low … high severity. Dot size: unit area.", fontsize=7.5, color=MUTED)
    ax.legend(handles=legend_handles(), loc="lower right", frameon=False, fontsize=8, title="AI class", title_fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "optE_agreement.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section_dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    a = ap.parse_args()
    out = a.out_dir or a.section_dir / "figures/pci_options"
    out.mkdir(parents=True, exist_ok=True)
    style()
    d = load(a.section_dir)
    opt_a(d, out)
    opt_b(d, out)
    opt_c(d, out, a.section_dir)
    opt_d(d, out)
    opt_e(d, out)
    print("written to", out)


if __name__ == "__main__":
    main()
