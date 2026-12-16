#!/usr/bin/env python
"""
damage_pipeline.py - ONE file: panoramas -> damage detection -> ground position -> clean damage list.
(Pavement distress workflow, Polito DIST. The PCI is a separate last step: pci.py / pci_blocks.py.)

Every step is one command:   python damage_pipeline.py <command> --help
  config    print every setting (all thresholds live in the CFG block of this file)
  cut       16 perspective views from every panorama
  prepare   build a YOLO dataset (train / val / test records, class map) from the labelled Torino views
  train     train one model on the prepared dataset
  compare   fair comparison of several weights on the same labelled images (P / R / F1 per class, IoU 0.5 and 0.3)
  review    pictures of false positives / missed labels, to check the labels by eye
  detect    run YOLO on the views (low confidence on purpose: nothing is lost early)
  masks     one road mask per panorama (Grounded-SAM, needs the sibling project)
  merge     views -> panorama boxes, class thresholds, duplicates, road mask       (-> combined.csv)
  locate    ground position of every detection from the LiDAR ground; pothole dip test
  clean     one detector box = one damage, on the road, sized (-> damages_clean.csv, gallery)
  run-all   cut -> detect -> masks -> merge -> locate -> clean in one go, with a funnel table

Rules of this file:
  * every threshold is in CFG below; a command line option overrides it for one run;
  * every step prints how many detections it removed (the funnel), so no filter is hidden;
  * heavy packages (torch, ultralytics, shapely, laspy) are imported only inside the command that needs them.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

# =====================================================================================================
# CFG - the ONE place for every setting. Values marked (tune) should be re-tuned with `compare`.
# =====================================================================================================
CFG = {
    "pano_w": 12288, "pano_h": 6144,           # the camera's own .cal file: 12288 x 6144
    "cut": {                                   # 16 road views: 8 yaws x 2 pitches (positive pitch = looking DOWN)
        "yaws": "0,45,90,135,180,225,270,315", "pitches": "15,45", "fov": 70.0, "size": "1280x720",
    },
    "classes": {                               # classes of the 5-class model (cracks + potholes + manhole as 'do not report')
        "names": ["D00", "D10", "D20", "D40", "D50"],
        "group": {"D00": "linear", "D10": "linear", "D01": "linear", "D11": "linear", "D20": "alligator",
                  "D40": "pothole", "D50": "manhole", "manhole": "manhole"},
        "bucket": {"linear": "Cracks", "alligator": "Cracks", "pothole": "Potholes", "manhole": "Manholes"},
    },
    "train": {"imgsz": 1280, "epochs": 50, "batch": 4, "patience": 20, "seed": 1, "workers": 4},
    "detect": {"imgsz": 1280, "conf": 0.10, "iou": 0.70, "max_det": 300},        # conf low on purpose (tune)
    "masks": {
        "negatives": "sidewalk,curb,grass,car", "scale": 4, "cam_height": 2.7, "keep_below": 50.0,
        "sandwich_m": 9.0, "sandwich_axes": "along", "cobble_ring": 0.6, "island_share": 0.03,
        "tie_margin": 0.34, "tie_sigma": 6.0, "hole_frac": 0.02, "box_threshold": 0.25, "text_threshold": 0.25,
        "soil_sat": 110, "green_sat": 70, "cobble_max_share": 0.35, "package_root": None, "config": None,
    },
    "merge": {
        # score threshold per class: the ONE place where weak detections are cut (tune with `compare`)
        "conf": {"D00": 0.20, "D10": 0.25, "D20": 0.15, "D40": 0.60, "D50": 0.25, "default": 0.25},
        "drop_rdd": ["D43", "D44"],            # crosswalk / white-line blur: never cracks
        "dedup_deg": 3.0, "dedup_iou": 0.30,
        "ioa_same": 0.0, "ioa_cross": 0.0,   # containment filter (0 = off): crack box mostly inside a better one (same class / other crack class)   # duplicates in overlapping views, same class GROUP, same panorama
        "min_lat": -56.0, "max_lat": 0.0,      # keep below the horizon, above the survey van
        "static_frac": 0.15, "static_groups": ["manhole"],
        "road_min_frac": 0.5, "road_unseen_drop": True,
        "pothole_on_manhole_deg": 3.0, "pothole_on_manhole_iou": 0.20, "pothole_in_crack_frac": 0.8,
    },
    "locate": {"min_dip": 0.03, "snr": 2.0, "site_radius": 1.0, "slack": 0.3, "ground_class": 2, "cloud_radius": 14.0},
    "clean": {
        "min_score": 0.0,                      # no second score filter: the thresholds are in CFG['merge']['conf']
        "dmin": 3.0, "dmax": 12.0,             # distance camera -> box on the ground, m (tune; clean9 used 3-8)
        "min_length": 0.5, "min_area": 0.5, "overlap": 0.30, "min_panos": 1, "road_share": 0.5,
    },
}


# =====================================================================================================
# small shared helpers (used by every block)
# =====================================================================================================
def log(*a):
    print(*a, flush=True)


def parse_size(s):
    w, h = s.lower().split("x")
    return int(w), int(h)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols):
    ensure_dir(os.path.dirname(os.path.abspath(path)) or ".")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def funnel_print(title, rows, out_path=None):
    """rows = [(label, count), ...] in order. Prints count, removed since the previous row and the share."""
    w = max(len(l) for l, _ in rows)
    lines = [title, ""]
    prev = None
    for label, n in rows:
        if prev is None or prev == 0:
            extra = ""
        else:
            extra = f"   -{prev - n:<6d} ({100.0 * (prev - n) / prev:4.1f}%)" if n <= prev else f"   +{n - prev}"
        lines.append(f"  {label:<{w}}  {n:7d}{extra}")
        prev = n
    text = "\n".join(lines)
    log(text)
    if out_path:
        ensure_dir(os.path.dirname(os.path.abspath(out_path)) or ".")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return text


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that also works with non-ASCII Windows paths (accents). Returns None if it cannot read."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except OSError:
        return None


def imwrite_u(path, img, params=None):
    """cv2.imwrite that also works with non-ASCII Windows paths. Returns True only if the file was written."""
    try:
        ext = os.path.splitext(path)[1] or ".png"
        ok, buf = cv2.imencode(ext, img, params or [])
        if not ok:
            return False
        buf.tofile(path)
        return True
    except OSError:
        return False


def pano_stem(name):
    return os.path.splitext(os.path.basename(name))[0]


TAG_RE = re.compile(r"^(.*)__yaw(-?\d+)_pitch([pn]\d+)_fov(\d+)$")


def parse_tag(stem):
    """'<pano>__yaw45_pitchp15_fov70' -> (pano, yaw, pitch, fov); positive pitch = looking down."""
    m = TAG_RE.match(stem)
    if not m:
        return None
    base, yaw_s, pitch_s, fov_s = m.groups()
    sign = 1 if pitch_s[0] == "p" else -1
    return base, float(yaw_s), sign * float(pitch_s[1:]), float(fov_s)


def register_config(sub):
    p = sub.add_parser("config", help="print every setting")
    p.set_defaults(func=lambda a: log(json.dumps(CFG, indent=2)))


# =====================================================================================================
# BLOCK 1 - geometry shared by all steps + `cut`
# Equirectangular panorama, camera 'forward' = horizontal centre. POSITIVE pitch looks DOWN toward the road
# (verified numerically in the old equirect_to_perspective.py; the maths is unchanged so old crops stay valid).
# =====================================================================================================
REDUCED = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
           4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


def local_ray_to_pano_xy(xi, yj, out_w, out_h, fov_deg, yaw_deg, pitch_deg, pano_w, pano_h):
    """crop pixel offsets from the crop centre -> panorama pixel (x, y). Works for arrays and scalars."""
    f = (out_w / 2) / np.tan(np.radians(fov_deg) / 2)
    x = xi / f
    y = -yj / f
    z = np.ones_like(x) if hasattr(x, "shape") else 1.0
    norm = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    x, y, z = x / norm, y / norm, z / norm
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    cos_p, sin_p = np.cos(pitch), np.sin(pitch)
    y2 = y * cos_p - z * sin_p
    z2 = y * sin_p + z * cos_p
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    x3 = x * cos_y + z2 * sin_y
    z3 = -x * sin_y + z2 * cos_y
    lon = np.arctan2(x3, z3)
    lat = np.arcsin(np.clip(y2, -1, 1))
    return (lon / (2 * np.pi) + 0.5) * pano_w, (0.5 - lat / np.pi) * pano_h


def build_remap(pano_w, pano_h, out_w, out_h, fov_deg, yaw_deg, pitch_deg):
    """cv2.remap tables that cut a rectilinear view out of an equirectangular panorama."""
    i = np.arange(out_w) - out_w / 2
    j = np.arange(out_h) - out_h / 2
    xi, yj = np.meshgrid(i, j)
    mx, my = local_ray_to_pano_xy(xi, yj, out_w, out_h, fov_deg, yaw_deg, pitch_deg, pano_w, pano_h)
    return mx.astype(np.float32), my.astype(np.float32)


def crop_pixel_to_pano_pixel(px, py, out_w, out_h, fov_deg, yaw_deg, pitch_deg, pano_w, pano_h):
    """a pixel (px, py) of a crop -> the same place in the panorama (used to bring detections back)."""
    return local_ray_to_pano_xy(px - out_w / 2, py - out_h / 2, out_w, out_h, fov_deg, yaw_deg, pitch_deg,
                                pano_w, pano_h)


def fmt_angle(a, signed=False):
    ai = int(round(a))
    if signed:
        return ("n" + str(abs(ai))) if ai < 0 else ("p" + str(ai))
    return str(ai % 360)


def load_traj(path):
    """trajectory csv (one row per panorama): name, camera xyz, direction xyz, up xyz."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) < 11:
                continue
            rows.append(dict(name=r[1].strip(),
                             c=np.array([float(r[2]), float(r[3]), float(r[4])]),
                             f=np.array([float(r[5]), float(r[6]), float(r[7])]),
                             u=np.array([float(r[8]), float(r[9]), float(r[10])])))
    return rows


def cam_basis(f, u):
    f = f / np.linalg.norm(f)
    r = np.cross(f, u)
    r /= np.linalg.norm(r)
    return r, f, np.cross(r, f)


def to_pixels(d, basis, W, H):
    """world direction vectors (N,3) -> equirectangular pixel coordinates."""
    r, f, u = basis
    x, y, z = d @ r, d @ f, d @ u
    lon = np.arctan2(x, y)
    lat = np.arctan2(z, np.hypot(x, y))
    return W / 2 + lon / (2 * np.pi) * W, H / 2 - lat / np.pi * H


def pixel_ray(px, py, basis, W, H):
    """equirectangular pixel -> unit direction in world axes (inverse of to_pixels)."""
    r, f, u = basis
    lon = (px / W - 0.5) * 2 * np.pi
    lat = (0.5 - py / H) * np.pi
    return np.cos(lat) * np.sin(lon) * r + np.cos(lat) * np.cos(lon) * f + np.sin(lat) * u


def box_to_ground(box, cam, f, u, zg, W, H):
    """the 4 corners of a panorama box on the horizontal plane z = zg (world x, y), or None if a corner ray
    does not go down."""
    x1, y1, x2, y2 = box
    basis = cam_basis(f, u)
    P = []
    for px, py in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        d = pixel_ray(px, py, basis, W, H)
        if d[2] >= -1e-6:
            return None
        P.append((cam + (zg - cam[2]) / d[2] * d)[:2])
    return np.array(P)


def cmd_cut(a):
    cfg = CFG["cut"]
    out_w, out_h = parse_size(a.size or cfg["size"])
    yaws = [float(v) for v in (a.yaws or cfg["yaws"]).split(",") if v.strip()]
    pitches = [float(v) for v in (a.pitches or cfg["pitches"]).split(",") if v.strip()]
    fov = a.fov if a.fov is not None else cfg["fov"]
    files = sorted(glob.glob(os.path.join(glob.escape(a.pano_dir), "*.jpg")))
    if not files:
        sys.exit(f"no .jpg panoramas in {a.pano_dir}")
    ensure_dir(a.out_dir)
    views = [(p, y) for p in pitches for y in yaws]
    expected = len(files) * len(views)
    log(f"{len(files)} panoramas x {len(views)} views = {expected} crops "
        f"(yaws {yaws}, pitches {pitches}, fov {fov}, {out_w}x{out_h})")
    # what the later steps need to know about this cut (merge / masks read it)
    with open(os.path.join(a.out_dir, "cut_info.json"), "w", encoding="utf-8") as fj:
        json.dump({"size": f"{out_w}x{out_h}", "fov": fov, "yaws": yaws, "pitches": pitches,
                   "pano_w": CFG["pano_w"], "pano_h": CFG["pano_h"]}, fj, indent=2)
    maps, ok = {}, 0
    unreadable, wrong_size, write_fail = [], [], []
    for n, f in enumerate(files, 1):
        pano = imread_u(f)
        if pano is None:
            log(f"  [error] cannot read {f}")
            unreadable.append(f)
            continue
        ph, pw = pano.shape[:2]
        if (pw, ph) != (CFG["pano_w"], CFG["pano_h"]):
            log(f"  [skip] {os.path.basename(f)} is {pw}x{ph}, the pipeline assumes {CFG['pano_w']}x{CFG['pano_h']} "
                f"(change pano_w / pano_h in CFG if the camera is different)")
            wrong_size.append(f)
            continue
        name = pano_stem(f)
        for pitch, yaw in views:
            key = (pw, ph, yaw, pitch)
            if key not in maps:
                maps[key] = build_remap(pw, ph, out_w, out_h, fov, yaw, pitch)
            mx, my = maps[key]
            crop = cv2.remap(pano, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            tag = f"__yaw{fmt_angle(yaw)}_pitch{fmt_angle(pitch, signed=True)}_fov{int(fov)}"
            if imwrite_u(os.path.join(a.out_dir, f"{name}{tag}.jpg"), crop):
                ok += 1
            else:
                write_fail.append(f"{name}{tag}")
        if n % 10 == 0 or n == len(files):
            log(f"  {n}/{len(files)} panoramas")
    log(f"done: {ok} of {expected} crops in {a.out_dir}")
    if unreadable or wrong_size or write_fail or ok < expected:
        log(f"[FAILED] {expected - ok} crops missing: {len(unreadable)} unreadable panoramas, "
            f"{len(wrong_size)} panoramas of the wrong size (skipped), {len(write_fail)} crops that could not be written")
        return 1
    return 0


def register_cut(sub):
    p = sub.add_parser("cut", help="perspective views from every panorama")
    p.add_argument("--pano-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--yaws", default=None)
    p.add_argument("--pitches", default=None)
    p.add_argument("--fov", type=float, default=None)
    p.add_argument("--size", default=None)
    p.set_defaults(func=cmd_cut)
# =====================================================================================================
# BLOCK 2 - dataset, training and evaluation:  prepare | train | compare | review      (prefix _te_)
# Everything that needs ultralytics is isolated in 5 tiny functions (_te_load_model, _te_model_names,
# _te_make_predictor, _te_yolo_train, _te_yolo_val). All the rest is plain Python and is unit-tested.
# =====================================================================================================
CFG_ADD_TE = {
    "eval": {
        "compare_classes": ["D00", "D10", "D20", "D40"],   # classes scored by compare / review (D50 = manhole: not a damage)
        "base_conf": 0.05,          # compare runs every model ONCE at this conf, then re-uses the detections
        "confs": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50],   # conf grid of the P/R/F1 sweep
        "ious": [0.5, 0.3],         # strict and loose match rule (loose: label boxes of cracks are loose)
        "miss_found_conf": 0.25,    # miss analysis: found_025 needs conf >= this
        "miss_iou": 0.5,            # miss analysis: IoU that counts as 'same object'
        "miss_mismatch_iou": 0.1,   # miss analysis: IoU from here up to miss_iou = box_mismatch, below = not_seen
        "image_exts": [".jpg", ".jpeg", ".png"],            # image types used by prepare / compare / review
        "progress_every": 50,       # print progress every N images
    },
    "review": {
        "conf": 0.25,               # detections below this are ignored
        "iou": 0.5,                 # match rule for FP / FN (original: 0.5; try 0.3 to hide loose-box 'errors')
        "fp_min_conf": 0.40,        # only false positives at least this confident are shown
        "n_fp": 45, "n_fn": 45,     # number of tiles per kind
        "tile_size": 520,           # pixels of one tile
        "tile_pad": 0.6,            # extra road around the box (share of the box size)
        "tile_min_box": 120,        # smallest crop side before padding, pixels
        "sheet_cols": 3, "sheet_rows": 3,                   # tiles per picture sheet = cols x rows
        "jpeg_quality": 88,
    },
}

_TE_GROUPS = ["found_025", "found_low", "wrong_class", "box_mismatch", "not_seen"]


# -----------------------------------------------------------------------------------------------------
# small file helpers
# -----------------------------------------------------------------------------------------------------
def _te_list_images(folder):
    exts = tuple(e.lower() for e in CFG["eval"]["image_exts"])
    return sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.lower().endswith(exts))


def _te_swap_images_labels(path):
    """'.../images/rec/x.jpg' -> '.../labels/rec/x.jpg' (LAST '/images/' is replaced). None if there is no /images/."""
    p = path.replace("\\", "/")
    k = p.rfind("/images/")
    if k < 0:
        return None
    return p[:k] + "/labels/" + p[k + len("/images/"):]


def _te_read_names_file(path):
    """classes.txt: one class per line; the first word of the line is the name. Index = line number."""
    with open(path, encoding="utf-8-sig") as f:
        lines = [l.strip() for l in f.read().splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    if any(not l for l in lines):
        sys.exit(f"[error] {path}: empty line inside the class list (it would shift the class ids)")
    return [l.split()[0] for l in lines]


def _te_names_to_list(names):
    """yaml 'names' (list or dict id -> name) -> list of names ordered by id."""
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    return [str(n) for n in names]


def _te_read_yaml(path):
    """data.yaml -> dict. Uses the yaml package if it is installed, else a tiny reader that understands
    the files written by `prepare` (scalars + a 'names:' block or list)."""
    try:
        import yaml
        with open(path, encoding="utf-8-sig") as f:
            return yaml.safe_load(f)
    except ImportError:
        pass
    d, in_names = {}, False
    with open(path, encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.rstrip()
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if in_names and line[0] in " \t":
                k, _, v = line.strip().partition(":")
                d["names"][int(k)] = v.strip().strip("'\"")
                continue
            in_names = False
            k, _, v = line.partition(":")
            k, v = k.strip(), v.strip()
            if k == "names" and not v:
                d["names"], in_names = {}, True
            elif k == "names" and v.startswith("["):
                d["names"] = [x.strip().strip("'\"") for x in v.strip("[]").split(",") if x.strip()]
            else:
                d[k] = v.strip("'\"")
    return d


# -----------------------------------------------------------------------------------------------------
# prepare
# -----------------------------------------------------------------------------------------------------
def _te_background_items(dirs, n, seed, exclude_names=()):
    """crack-free images (cars, markings, cobbles, clean road) -> [(image, None, out_name)], at most n (0 = all), a
    random but reproducible choice. They are train-only hard negatives: the label file written is empty."""
    import random
    pool = []
    for k, d in enumerate(dirs):
        if not os.path.isdir(d):
            sys.exit(f"[error] --background-dir not found: {d}")
        pool += [(f, f"bg{k}_{os.path.basename(f)}") for f in _te_list_images(d)]
    if not pool:
        sys.exit(f"[error] no images in --background-dir {dirs}")
    pool.sort()
    if n and n < len(pool):
        pool = random.Random(seed).sample(pool, n)
    return [(f, None, nm) for f, nm in pool]


def _te_check_disjoint(splits):
    """splits = {'train': [records], ...}. A record in two splits = data leakage -> stop."""
    seen = {}
    for sp, recs in splits.items():
        for r in recs:
            key = r.lower()
            if key in seen and seen[key] != sp:
                sys.exit(f"[error] DATA LEAKAGE: record '{r}' is in split '{seen[key]}' and in split '{sp}'. "
                         f"Train, val and test must use different records (different streets). Nothing was written.")
            seen[key] = sp


def _te_record_items(data_root, rec):
    """all images of one record -> [(image_path, label_path, out_name)]; the out name starts with the record name."""
    img_dir = os.path.join(data_root, "images", rec)
    lab_dir = os.path.join(data_root, "labels", rec)
    if not os.path.isdir(img_dir):
        sys.exit(f"[error] image folder of record '{rec}' not found: {img_dir}")
    files = _te_list_images(img_dir)
    if not files:
        sys.exit(f"[error] no images in {img_dir}")
    return [(f, os.path.join(lab_dir, os.path.splitext(os.path.basename(f))[0] + ".txt"),
             f"{rec}_{os.path.basename(f)}") for f in files]


def _te_rdd_items(list_path, other_records):
    """rdd list file -> (items, problems Counter). Label path = image path with /images/ -> /labels/, ext .txt.
    An image under a val/test record folder is a leak -> stop."""
    items, prob = [], Counter()
    other = {r.lower() for r in other_records}
    with open(list_path, encoding="utf-8-sig") as f:
        lines = [l.strip().strip('"') for l in f.read().splitlines()]
    for l in lines:
        if not l or l.startswith("#"):
            continue
        parts = [p.lower() for p in l.replace("\\", "/").split("/")]
        hit = other.intersection(parts)
        if hit:
            sys.exit(f"[error] DATA LEAKAGE: rdd-list image {l} lies in record folder {sorted(hit)} "
                     f"which is a val/test record. The rdd list goes to train only.")
        lab = _te_swap_images_labels(l)
        if lab is None:
            prob["no '/images/' in the path (label folder unknown)"] += 1
            log(f"  [skip] rdd list: no '/images/' in {l}")
            continue
        if not os.path.isfile(l):
            prob["image file does not exist"] += 1
            log(f"  [skip] rdd list: image not found {l}")
            continue
        lab = os.path.splitext(lab)[0] + ".txt"
        parent = os.path.basename(os.path.dirname(l.replace("\\", "/")))
        items.append((l, lab, f"rdd_{parent}_{os.path.basename(l)}"))
    return items, prob


def _te_poly_to_bbox(vals):
    """polygon values [x1,y1,x2,y2,...] (normalised) -> (xc, yc, w, h) of its bounding box, or None if not a polygon."""
    if len(vals) < 6 or len(vals) % 2:
        return None
    xs, ys = vals[0::2], vals[1::2]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def _te_convert_label_lines(text, src_names, new_idx):
    """text of one label file -> (new lines, stats Counter, dropped Counter by original class name).
    Keeps only classes that are in new_idx (remapped). Never silent: bad / unknown / dropped lines are counted."""
    out, st, dropped = [], Counter(), Counter()
    for raw in text.splitlines():
        p = raw.split()
        if not p:
            continue
        if len(p) < 5:
            st["bad_line"] += 1
            continue
        try:
            cid = int(p[0])
        except ValueError:
            st["bad_line"] += 1
            continue
        if cid < 0 or cid >= len(src_names):
            st["unknown_class_id"] += 1
            continue
        try:
            vals = [float(v) for v in p[1:]]
        except ValueError:
            st["bad_line"] += 1
            continue
        if len(p) > 5:                                 # polygon (segment) line -> bounding box
            bb = _te_poly_to_bbox(vals)
            if bb is None:
                st["bad_line"] += 1
                continue
            p = [p[0]] + [f"{v:.6f}" for v in bb]
            st["polygons_converted"] += 1
        st["boxes_read"] += 1
        name = src_names[cid]
        if name in new_idx:
            out.append(" ".join([str(new_idx[name])] + p[1:]))
        else:
            dropped[name] += 1
    return out, st, dropped


def _te_place_image(src, dst, force_copy=False):
    """hardlink; copy if the link is not possible (other disk, no rights) or force_copy. Returns 'link' or 'copy'."""
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        if force_copy:
            raise OSError("copy requested")
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _te_prepare_split(split, items, out_dir, src_names, new_idx, new_names, force_copy=False):
    img_out = ensure_dir(os.path.join(out_dir, "images", split))
    lab_out = ensure_dir(os.path.join(out_dir, "labels", split))
    S = dict(images=0, no_label_file=0, bg_added=0, background=0, link=0, copy=0, name_clash=0,
             stats=Counter(), dropped=Counter(), kept=Counter(), img_with_class=Counter())
    used = set()
    for src, lab, name in items:
        stem, ext = os.path.splitext(name)
        if stem.lower() in used:                       # same STEM twice in one split (a.jpg + a.png share a.txt): make it unique
            n = 2
            while f"{stem}_{n}".lower() in used:
                n += 1
            name = f"{stem}_{n}{ext}"
            S["name_clash"] += 1
        used.add(os.path.splitext(name)[0].lower())
        text = ""
        if lab is None:                                # extra background image (no objects by definition)
            S["bg_added"] += 1
        elif os.path.isfile(lab):
            with open(lab, encoding="utf-8-sig", errors="replace") as f:
                text = f.read()
        else:
            S["no_label_file"] += 1
        lines, st, dropped = _te_convert_label_lines(text, src_names, new_idx)
        S["stats"].update(st)
        S["dropped"].update(dropped)
        for ln in lines:
            S["kept"][new_names[int(ln.split()[0])]] += 1
        for cn in {new_names[int(ln.split()[0])] for ln in lines}:
            S["img_with_class"][cn] += 1
        if not lines:
            S["background"] += 1
        with open(os.path.join(lab_out, os.path.splitext(name)[0] + ".txt"), "w", newline="\n") as f:
            f.write("".join(l + "\n" for l in lines))   # empty file = background image
        S[_te_place_image(src, os.path.join(img_out, name), force_copy)] += 1
        S["images"] += 1
    return S


def _te_write_data_yaml(out_dir, new_names, split_names):
    """hand-written yaml (no yaml package needed)."""
    p = os.path.abspath(out_dir).replace("\\", "/")
    L = [f'path: "{p}"', "train: images/train", "val: images/val"]
    if "test" in split_names:
        L.append("test: images/test")
    L.append("names:")
    L += [f"  {i}: {n}" for i, n in enumerate(new_names)]
    path = os.path.join(out_dir, "data.yaml")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    return path


def _te_prepare_report(splits_recs, results, new_names, src_names, rdd_prob, rdd_list):
    """readable text for prepare_report.txt"""
    L = ["PREPARE REPORT", "",
         f"new classes : {', '.join(f'{i}={n}' for i, n in enumerate(new_names))}",
         f"old classes : {', '.join(f'{i}={n}' for i, n in enumerate(src_names))}", ""]
    for sp, recs in splits_recs.items():
        L.append(f"split {sp}: records {', '.join(recs) if recs else '-'}" + ("  + rdd list" if sp == "train" and rdd_list else ""))
    if rdd_prob:
        L.append("rdd list lines skipped: " + "; ".join(f"{k}: {v}" for k, v in rdd_prob.items()))
    L.append("")
    w = max(len(n) for n in new_names)
    L.append("images and boxes per class per split  (boxes / images that contain the class)")
    L.append(f"  {'class':<{w}}  " + "  ".join(f"{sp:>14}" for sp in results))
    for n in new_names:
        L.append(f"  {n:<{w}}  " + "  ".join(f"{results[sp]['kept'][n]:>7} /{results[sp]['img_with_class'][n]:>5}" for sp in results))
    L.append(f"  {'IMAGES':<{w}}  " + "  ".join(f"{results[sp]['images']:>14}" for sp in results))
    L.append(f"  {'background':<{w}}  " + "  ".join(f"{results[sp]['background']:>14}" for sp in results))
    L.append("  (background = image with no box left: kept on purpose as hard negative)")
    L.append("")
    all_drop = sorted({k for r in results.values() for k in r["dropped"]})
    L.append("boxes dropped per original class (class is not in the new model; the image stays as background)")
    if all_drop:
        wd = max(len(k) for k in all_drop)
        for k in all_drop:
            L.append(f"  {k:<{wd}}  " + "  ".join(f"{sp}: {results[sp]['dropped'][k]}" for sp in results))
    else:
        L.append("  none")
    L.append("")
    for sp, r in results.items():
        st = r["stats"]
        rows = [("boxes in the label files", st["boxes_read"]),
                ("after dropping other classes", st["boxes_read"] - sum(r["dropped"].values())),
                ]
        L.append(funnel_print(f"funnel {sp}", rows))
        L.append(f"    images {r['images']}, images without label file {r['no_label_file']} (treated as background), "
                 f"bad label lines {st['bad_line']}, unknown class ids {st['unknown_class_id']}, "
                 f"polygon lines converted to boxes {st['polygons_converted']}")
        if r["bg_added"]:
            L.append(f"    extra background images added (--background-dir): {r['bg_added']}")
        L.append(f"    files: {r['link']} hardlinked, {r['copy']} copied, {r['name_clash']} names made unique")
        L.append("")
    return "\n".join(L)


def cmd_prepare(a):
    """prepare - build the YOLO dataset of the 5-class model from the labelled Torino views.
    READS  <data-root>\\images\\<record>\\*.jpg and <data-root>\\labels\\<record>\\*.txt of every record,
           the old classes.txt, and (optional) an rdd list file (one image path per line; train only).
    WRITES <out-dir>\\images\\{train,val,test}, <out-dir>\\labels\\{train,val,test} (class ids remapped; other
           classes removed, their images stay as background), data.yaml and prepare_report.txt.
    A record in two splits stops the run (data leakage). Polygon label lines become boxes (min/max of the points).
    Images are hardlinked (copy if not possible). A hardlink IS the original file: Ultralytics may repair a
    truncated jpg in place, so use --copy if the originals must never change.
    Example: python damage_pipeline.py prepare --data-root D:\\data\\yolo_dataset --train-records record002 record005 record014
             --val-records record013 --src-classes D:\\data\\yolo_dataset\\classes.txt --out-dir D:\\data\\ds5"""
    classes = a.classes or CFG["classes"]["names"]
    new_idx = {n: i for i, n in enumerate(classes)}
    src_names = _te_read_names_file(a.src_classes)
    lost = [c for c in classes if c not in src_names]
    if lost:
        sys.exit(f"[error] new classes {lost} are not in {a.src_classes} (old classes: {src_names})")
    splits = {"train": list(dict.fromkeys(a.train_records)), "val": list(dict.fromkeys(a.val_records))}
    if a.test_records:
        splits["test"] = list(dict.fromkeys(a.test_records))
    _te_check_disjoint(splits)
    if not os.path.isdir(a.data_root):
        sys.exit(f"[error] data root not found: {a.data_root}")
    # output folders: refuse to mix a new dataset with an old one
    for sp in ("train", "val", "test"):
        for kind in ("images", "labels"):
            d = os.path.join(a.out_dir, kind, sp)
            if os.path.isdir(d) and os.listdir(d):
                if not a.overwrite:
                    sys.exit(f"[error] {d} is not empty. Use --overwrite to delete the old split folders first.")
                shutil.rmtree(d)
                if os.path.isfile(d + ".cache"):
                    os.remove(d + ".cache")
    items = {sp: [it for r in recs for it in _te_record_items(a.data_root, r)] for sp, recs in splits.items()}
    rdd_prob = Counter()
    if a.rdd_list:
        other = splits["val"] + splits.get("test", [])
        rdd, rdd_prob = _te_rdd_items(a.rdd_list, other)
        log(f"rdd list: {len(rdd)} images added to train, {sum(rdd_prob.values())} lines skipped")
        items["train"] += rdd
    if getattr(a, "background_dir", None):
        bg = _te_background_items(a.background_dir, a.n_background, a.seed)
        log(f"background images added to train: {len(bg)} (empty label files; hard negatives)")
        items["train"] += bg
    ensure_dir(a.out_dir)
    results = {}
    for sp, its in items.items():
        log(f"split {sp}: {len(its)} images")
        results[sp] = _te_prepare_split(sp, its, a.out_dir, src_names, new_idx, classes, a.copy)
    ypath = _te_write_data_yaml(a.out_dir, classes, list(results))
    rep = _te_prepare_report(splits, results, classes, src_names, rdd_prob, a.rdd_list)
    with open(os.path.join(a.out_dir, "prepare_report.txt"), "w", encoding="utf-8") as f:
        f.write(rep + "\n")
    log(f"wrote {ypath} and prepare_report.txt")
    return 0


def register_prepare(sub):
    p = sub.add_parser("prepare", help="build a YOLO dataset (train / val / test records, class map)",
                       description=cmd_prepare.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="folder with images\\<record> and labels\\<record>")
    p.add_argument("--train-records", nargs="+", required=True)
    p.add_argument("--val-records", nargs="+", required=True)
    p.add_argument("--test-records", nargs="+", default=[])
    p.add_argument("--rdd-list", default=None, help="text file, one image path per line (goes to train only)")
    p.add_argument("--background-dir", nargs="+", default=None,
                   help="folder(s) of crack-free images added to TRAIN as hard negatives (cars, markings, cobbles, "
                        "clean road; e.g. views of region 1 section 1 without damage). Never put labelled test views here.")
    p.add_argument("--n-background", type=int, default=0, help="use at most this many of them (0 = all)")
    p.add_argument("--seed", type=int, default=1, help="random choice of the background images")
    p.add_argument("--src-classes", required=True, help="classes.txt of the old labels")
    p.add_argument("--classes", nargs="+", default=None, help="new classes (default CFG['classes']['names'])")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--overwrite", action="store_true", help="delete old split folders in out-dir first")
    p.add_argument("--copy", action="store_true",
                   help="copy the images instead of hard links (use it if the originals must never change)")
    p.set_defaults(func=cmd_prepare)


# -----------------------------------------------------------------------------------------------------
# train
# -----------------------------------------------------------------------------------------------------
def _te_train_kwargs(a):
    """the ultralytics arguments (only well-known ones). Defaults from CFG['train']."""
    t = CFG["train"]
    pick = lambda v, k: t[k] if v is None else v
    kw_base = dict(data=os.path.abspath(a.data), epochs=pick(a.epochs, "epochs"), imgsz=pick(a.imgsz, "imgsz"),
                batch=pick(a.batch, "batch"), patience=pick(a.patience, "patience"), seed=pick(a.seed, "seed"),
                workers=pick(a.workers, "workers"), project=os.path.abspath(a.project), name=a.name, exist_ok=bool(getattr(a, "exist_ok", False)))
    return _te_train_extras(a, kw_base)


def _te_train_extras(a, kw):
    """augmentation options, only passed to ultralytics when given (otherwise its own defaults stay in force)."""
    for k in ("mosaic", "mixup", "close_mosaic", "fliplr", "scale"):
        v = getattr(a, k, None)
        if v is not None:
            kw[k] = v
    return kw


def _te_yolo_train(start_weights, kwargs):
    """MODEL CALL (not testable without ultralytics). Returns the best.pt path ultralytics reports, or None."""
    from ultralytics import YOLO
    model = YOLO(start_weights)
    model.train(**kwargs)
    best = getattr(getattr(model, "trainer", None), "best", None)
    return str(best) if best else None


def cmd_train(a):
    """train - train one YOLO model on a dataset made by `prepare`.
    READS  data.yaml and a starting model (--model: yolov8s.pt, yolo11s.pt, yolo26s.pt or a path to a .pt).
    WRITES <project>\\<name>\\ (ultralytics run folder: weights\\best.pt, results.csv, ...) and train_args.txt there.
    TO COMPARE YOLO VERSIONS FAIRLY: run `train` once per model with EXACTLY the same --data, --epochs, --imgsz,
    --batch and --seed (they are written to train_args.txt), then run `compare` on the best.pt files.
    --resume-from-weights: start from these weights (e.g. an older best.pt) instead of --model; it is a new
    training that begins from them, it does not continue the old epoch counter.
    Example: python damage_pipeline.py train --data D:\\data\\ds5\\data.yaml --model yolo11s.pt --name y11s --project D:\\runs"""
    if getattr(a, "seeds", None):                      # repeats: one full run per seed (name_s<seed>)
        rc = 0
        for sd in dict.fromkeys(a.seeds):
            b = argparse.Namespace(**vars(a))
            b.seeds, b.seed, b.name = None, sd, f"{a.name}_s{sd}"
            log(f"=== seed {sd}: run {b.name} ===")
            rc |= cmd_train(b)
        return rc
    if not os.path.isfile(a.data):
        sys.exit(f"[error] data file not found: {a.data}  (run `prepare` first)")
    start = a.resume_from_weights or a.model
    if a.resume_from_weights and not os.path.isfile(a.resume_from_weights):
        sys.exit(f"[error] --resume-from-weights not found: {a.resume_from_weights}")
    if ("/" in start or "\\" in start) and not os.path.isfile(start):
        sys.exit(f"[error] model file not found: {start}")
    kw = _te_train_kwargs(a)
    old_w = os.path.join(kw["project"], a.name, "weights")
    if not kw["exist_ok"] and os.path.isdir(old_w) and any(n.endswith(".pt") for n in os.listdir(old_w)):
        sys.exit(f"[error] {os.path.join(kw['project'], a.name)} already has trained weights. Use another --name, "
                 f"or --exist-ok to overwrite that run.")
    run_dir = ensure_dir(os.path.join(kw["project"], a.name))
    lines = [f"start weights: {start}", f"--model: {a.model}"] + [f"{k}: {v}" for k, v in kw.items()]
    lines.append(f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    with open(os.path.join(run_dir, "train_args.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("training with:\n  " + "\n  ".join(lines))
    best = _te_yolo_train(start, kw)
    expected = os.path.join(run_dir, "weights", "best.pt")
    if not best or not os.path.isfile(best):
        best = expected
    if not os.path.isfile(best):
        log(f"[warning] best.pt not found (looked at {best}): look in {run_dir}")
        return 1
    log(f"best weights: {best}")
    return 0


def register_train(sub):
    p = sub.add_parser("train", help="train one model on the prepared dataset",
                       description=cmd_train.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="data.yaml from `prepare`")
    p.add_argument("--model", required=True, help="yolov8s.pt, yolo11s.pt, yolo26s.pt or a path to a .pt")
    p.add_argument("--name", required=True, help="run name")
    p.add_argument("--project", required=True, help="folder for the run folders")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="train once per seed (runs <name>_s<seed>); use 3 seeds to see which differences are real")
    p.add_argument("--mosaic", type=float, default=None, help="mosaic probability (ultralytics default 1.0)")
    p.add_argument("--mixup", type=float, default=None, help="mixup probability (ultralytics default 0.0)")
    p.add_argument("--close-mosaic", dest="close_mosaic", type=int, default=None, help="last N epochs without mosaic")
    p.add_argument("--fliplr", type=float, default=None, help="horizontal flip probability")
    p.add_argument("--scale", type=float, default=None, help="scale augmentation gain")
    p.add_argument("--exist-ok", action="store_true", help="allow overwriting an existing run folder with weights")
    p.add_argument("--resume-from-weights", default=None, help="start from these weights instead of --model")
    p.set_defaults(func=cmd_train)


# -----------------------------------------------------------------------------------------------------
# model calls (the ONLY places that touch ultralytics)
# -----------------------------------------------------------------------------------------------------
def _te_load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


def _te_model_names(model):
    return {int(k): str(v) for k, v in model.names.items()}


def _te_model_nms_free(model):
    """True / False / None (unknown). End-to-end (NMS-free) heads have .end2end = True. Never crashes."""
    try:
        v = getattr(model.model.model[-1], "end2end", None)
        return None if v is None else bool(v)
    except Exception:
        return None


def _te_make_predictor(model, imgsz, conf):
    """-> predict(img) -> [(class name, conf, [x1,y1,x2,y2]), ...]  (pixel boxes). iou / max_det from CFG['detect']."""
    names = _te_model_names(model)
    d = CFG["detect"]

    def predict(img):
        res = model.predict(img, imgsz=imgsz, conf=conf, iou=d["iou"], max_det=d["max_det"], verbose=False)[0]
        return [(names[int(c)], float(s), [float(v) for v in b])
                for c, s, b in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy.tolist())]
    return predict


def _te_yolo_val(weights, data, split, imgsz):
    """MODEL CALL. ultralytics val -> {class name: (map50, map50-95), 'ALL': (...)}. None if it fails."""
    try:
        m = _te_load_model(weights)
        r = m.val(data=data, split=split, imgsz=imgsz, plots=False, verbose=False)
        names = _te_model_names(m)
        out = {"ALL": (float(r.box.map50), float(r.box.map))}
        for k, ci in enumerate(r.box.ap_class_index):
            out[names[int(ci)]] = (float(r.box.ap50[k]), float(r.box.ap[k].mean()))
        return out
    except Exception as e:                       # never silent: the caller logs it
        log(f"  [warning] ultralytics val failed for {weights}: {e}")
        return None


# -----------------------------------------------------------------------------------------------------
# matching and metrics (pure python)
# -----------------------------------------------------------------------------------------------------
def _te_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _te_match(gt, dets, thr):
    """greedy, class-aware, by confidence. gt = [(cls, box)], dets = [(cls, conf, box)].
    Returns (pairs [(det_index, gt_index, iou)], set of matched gt indexes). One label can be matched once."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i][1])
    used, pairs = set(), []
    for i in order:
        c, s, b = dets[i]
        best, bj = 0.0, -1
        for j, (gc, gb) in enumerate(gt):
            if gc == c and j not in used:
                v = _te_iou(b, gb)
                if v > best:
                    best, bj = v, j
        if bj >= 0 and best >= thr:
            used.add(bj)
            pairs.append((i, bj, best))
    return pairs, used


def _te_prf(nl, nd, nm):
    p = nm / nd if nd else 0.0
    r = nm / nl if nl else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def _te_count(data, cset, cf, thr):
    """labels, detections (conf >= cf), matches of the classes in cset over all images"""
    nl = nd = nm = 0
    for it in data:
        g = [(c, b) for c, b in it["gt"] if c in cset]
        d = [t for t in it["pr"] if t[0] in cset and t[1] >= cf]
        pairs, _ = _te_match(g, d, thr)
        nl += len(g)
        nd += len(d)
        nm += len(pairs)
    return nl, nd, nm


def _te_sweep(data, classes, confs, ious):
    """rows (raw floats) for every IoU x class (+ ALL) x conf. Same columns as the old pr_sweep.csv."""
    groups = [(c, {c}) for c in classes] + [("ALL", set(classes))]
    rows = []
    for thr in ious:
        for label, cset in groups:
            for cf in confs:
                nl, nd, nm = _te_count(data, cset, cf, thr)
                p, r, f1 = _te_prf(nl, nd, nm)
                rows.append(dict(iou=thr, cls=label, conf=cf, labels=nl, dets=nd, matched=nm,
                                 precision=p, recall=r, f1=f1))
    return rows


def _te_best(rows):
    """best F1 per (cls, iou). Ties: the HIGHER conf wins (fewer detections). No labels or F1 = 0 -> conf None.
    Returns {(cls, iou): dict(best_f1, best_conf, precision, recall, labels, dets, matched, edge)}."""
    out = {}
    keys = []
    for r in rows:
        k = (r["cls"], r["iou"])
        if k not in out:
            out[k] = None
            keys.append(k)
    for k in keys:
        sub = [r for r in rows if (r["cls"], r["iou"]) == k]
        confs = sorted(r["conf"] for r in sub)
        top = None
        for r in sorted(sub, key=lambda r: r["conf"]):
            if top is None or r["f1"] >= top["f1"] - 1e-12:
                top = r
        if top is None or top["labels"] == 0 or top["f1"] <= 0:
            out[k] = dict(best_f1=0.0, best_conf=None, precision=0.0, recall=0.0,
                          labels=sub[0]["labels"], dets=0, matched=0, edge="")
        else:
            edge = "low" if top["conf"] == confs[0] and len(confs) > 1 else ("high" if top["conf"] == confs[-1] else "")
            out[k] = dict(best_f1=top["f1"], best_conf=top["conf"], precision=top["precision"], recall=top["recall"],
                          labels=top["labels"], dets=top["dets"], matched=top["matched"], edge=edge)
    return out


def _te_miss_group(gc, gb, preds):
    """one label -> its miss group. preds = all detections of the image [(cls, conf, box)] (any class)."""
    e = CFG["eval"]
    same_ok = [s for c, s, b in preds if c == gc and _te_iou(b, gb) >= e["miss_iou"]]
    other_ok = [s for c, s, b in preds if c != gc and _te_iou(b, gb) >= e["miss_iou"]]
    any_mid = any(e["miss_mismatch_iou"] <= _te_iou(b, gb) < e["miss_iou"] for c, s, b in preds)
    if same_ok and max(same_ok) >= e["miss_found_conf"]:
        return "found_025"
    if same_ok:
        return "found_low"
    if other_ok:
        return "wrong_class"
    if any_mid:
        return "box_mismatch"
    return "not_seen"


def _te_miss_rows(data, keep):
    rows = []
    for it in data:
        gt = [(c, b) for c, b in it["gt"] if c in keep]
        for gc, gb in gt:
            rows.append(dict(image=os.path.basename(it["file"]), cls=gc, group=_te_miss_group(gc, gb, it["pr"]),
                             w=round(gb[2] - gb[0]), h=round(gb[3] - gb[1])))
    return rows


def _te_miss_table(rows):
    """{cls: {group: n}} and {group: (n, median w, median h)}"""
    per = defaultdict(lambda: Counter())
    for r in rows:
        per[r["cls"]][r["group"]] += 1
    med = {}
    for g in _TE_GROUPS:
        sub = [r for r in rows if r["group"] == g]
        if sub:
            med[g] = (len(sub), int(np.median([r["w"] for r in sub])), int(np.median([r["h"] for r in sub])))
    return per, med


# -----------------------------------------------------------------------------------------------------
# reading the labelled street, running a model once
# -----------------------------------------------------------------------------------------------------
def _te_read_labels(path, w, h, id_to_name):
    """YOLO txt -> ([(class name, [x1,y1,x2,y2] pixels)], bad lines, unknown ids, polygons converted to boxes).
    Polygon lines (> 5 columns) become the bounding box of their points."""
    out, bad, unk, poly = [], 0, 0, 0
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            try:
                if len(p) < 5:
                    raise ValueError
                cid = int(p[0])
                vals = [float(v) for v in p[1:]]
                if len(p) > 5:
                    bb = _te_poly_to_bbox(vals)
                    if bb is None:
                        raise ValueError
                    vals = list(bb)
                    poly += 1
                x, y, bw, bh = vals
            except ValueError:
                bad += 1
                continue
            if cid not in id_to_name:
                unk += 1
                continue
            out.append((id_to_name[cid], [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
    return out, bad, unk, poly


def _te_collect(files, labels_dir, label_names, keep, predict):
    """run predict(img) once per image and read its labels (only the classes in keep).
    Returns (data, stats). data item = dict(file, w, h, gt [(cls, box)], pr [(cls, conf, box)] ALL classes)."""
    id_to_name = dict(enumerate(label_names))
    data, st = [], Counter()
    every = CFG["eval"]["progress_every"]
    for k, f in enumerate(files, 1):
        img = imread_u(f)
        if img is None:
            st["unreadable"] += 1
            log(f"  [skip] cannot read image {f}")
            continue
        h, w = img.shape[:2]
        lp = os.path.join(labels_dir, os.path.splitext(os.path.basename(f))[0] + ".txt")
        gt_all = []
        if os.path.isfile(lp):
            gt_all, bad, unk, poly = _te_read_labels(lp, w, h, id_to_name)
            st["polygons_converted"] += poly
            st["bad_label_lines"] += bad
            st["unknown_label_ids"] += unk
        else:
            st["no_label_file"] += 1
        gt = [(c, b) for c, b in gt_all if c in keep]
        st["labels_all"] += len(gt_all)
        st["labels_kept"] += len(gt)
        data.append(dict(file=f, w=w, h=h, gt=gt, pr=predict(img)))
        if k % every == 0:
            log(f"  {k}/{len(files)}")
    st["images_found"] = len(files)
    st["images_used"] = len(data)
    if not data:
        sys.exit(f"[error] none of the {len(files)} images could be read: nothing to evaluate")
    if st["labels_kept"] == 0:
        sys.exit(f"[error] no labels of the classes {sorted(keep)} found in {labels_dir} for the {len(data)} readable "
                 f"images ({st['no_label_file']} without label file, {st['labels_all']} labels of other classes). "
                 f"Check --labels, --labels-names and --classes. No table is written.")
    return data, st


def _te_model_tag(path, used):
    """short unique name of a weights file: run folder name for .../<run>/weights/best.pt, else the file stem"""
    p = os.path.abspath(path)
    stem = os.path.splitext(os.path.basename(p))[0]
    parent = os.path.basename(os.path.dirname(p))
    if parent.lower() == "weights":
        tag = os.path.basename(os.path.dirname(os.path.dirname(p))) or stem
        if stem.lower() not in ("best", "last"):
            tag += "_" + stem
    else:
        tag = stem
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag) or "model"
    base, n = tag, 2
    while tag in used:
        tag = f"{base}_{n}"
        n += 1
    used.add(tag)
    return tag


def _te_resolve_inputs(a):
    """--images + --labels, or --data + --split -> (images_dir, labels_dir, label_names, data_path)"""
    have_dir = bool(a.images or a.labels)
    if a.data and have_dir:
        sys.exit("[error] give either --images and --labels, or --data and --split, not both")
    if not a.data and not (a.images and a.labels):
        sys.exit("[error] give --images and --labels (one street), or --data and --split")
    names = None
    if a.data:
        if not os.path.isfile(a.data):
            sys.exit(f"[error] data file not found: {a.data}")
        y = _te_read_yaml(a.data)
        root = str(y.get("path") or "")
        base = os.path.dirname(os.path.abspath(a.data))
        root = root if os.path.isabs(root) else os.path.join(base, root)
        entry = y.get(a.split)
        if not isinstance(entry, str) or entry.lower().endswith(".txt"):
            sys.exit(f"[error] split '{a.split}' in {a.data} must be ONE image folder (found: {entry!r})")
        img_dir = entry if os.path.isabs(entry) else os.path.join(root, entry)
        lab = _te_swap_images_labels(img_dir.rstrip("/\\") + "/")
        if lab is None:
            sys.exit(f"[error] cannot find the label folder: no '/images/' in {img_dir}")
        lab_dir = lab.rstrip("/")
        names = _te_names_to_list(y["names"]) if y.get("names") is not None else None
    else:
        img_dir, lab_dir = a.images, a.labels
    for d in (img_dir, lab_dir):
        if not os.path.isdir(d):
            sys.exit(f"[error] folder not found: {d}")
    if a.labels_names:
        ln = a.labels_names
        names = _te_read_names_file(ln[0]) if len(ln) == 1 and os.path.isfile(ln[0]) else list(ln)
    if names is None:
        sys.exit("[error] --labels-names is required with --images/--labels: the class order of the label files must not "
                 "be guessed. Give the classes.txt of the labels or the names in id order, e.g. "
                 "--labels-names D00 D10 D20 D40 D50   (or --labels-names D:\\data\\classes.txt). "
                 "With --data the names come from data.yaml.")
    return img_dir, lab_dir, names, (a.data or None)


def _te_check_label_ids(files, labels_dir, names):
    """stop if a label file has a class id >= len(names): the class order is wrong or incomplete."""
    for f in files:
        lp = os.path.join(labels_dir, os.path.splitext(os.path.basename(f))[0] + ".txt")
        if not os.path.isfile(lp):
            continue
        with open(lp, encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                p = line.split()
                if not p:
                    continue
                try:
                    cid = int(p[0])
                except ValueError:
                    continue                               # malformed line: counted later by _te_read_labels
                if cid < 0 or cid >= len(names):
                    sys.exit(f"[error] {lp}: class id {cid} but only {len(names)} class names are known {names}. "
                             f"The label class order is wrong or incomplete: give the full list with --labels-names.")


def _te_eval_model(weights, tag, files, labels_dir, label_names, classes, imgsz):
    """run ONE model once on the labelled street and compute sweep, best conf and miss groups."""
    e = CFG["eval"]
    model = _te_load_model(weights)
    nms_free = _te_model_nms_free(model)
    if nms_free:
        log(f"NOTE: model {tag} is end-to-end (NMS-free): the iou setting has no effect")
    mnames = set(_te_model_names(model).values())
    present = [c for c in classes if c in mnames]
    no_model = [c for c in classes if c not in mnames]
    no_label = [c for c in classes if c not in label_names]
    if no_model:
        log(f"  [note] {tag}: classes {no_model} are not in this model: skipped for it (also in ALL)")
    if no_label:
        log(f"  [warning] classes {no_label} are not in the label class list: they will show 0 labels")
    if not present:
        sys.exit(f"[error] model {weights} has none of the classes {classes}")
    data, st = _te_collect(files, labels_dir, label_names, set(present),
                           _te_make_predictor(model, imgsz, e["base_conf"]))
    rows = _te_sweep(data, present, e["confs"], e["ious"])
    miss = _te_miss_rows(data, set(present))
    per_cls = Counter(c for it in data for c, _ in it["gt"])
    return dict(tag=tag, weights=weights, present=present, stats=st, rows=rows, best=_te_best(rows),
                miss=miss, val=None, data=data, n_det=sum(len(it["pr"]) for it in data), labels_per_class=per_cls,
                images_with_labels=sum(1 for it in data if it["gt"]), nms_free=nms_free)


# -----------------------------------------------------------------------------------------------------
# compare: output
# -----------------------------------------------------------------------------------------------------
def _te_r3(r):
    o = dict(r)
    for k in ("precision", "recall", "f1"):
        o[k] = round(o[k], 3)
    return o


def _te_long_rows(res):
    """long format: model, section, cls, iou, conf, metric, value"""
    L, m = [], res["tag"]
    nf = {True: "true", False: "false"}.get(res.get("nms_free"), "unknown")
    for r in res["rows"]:
        for k in ("labels", "dets", "matched", "precision", "recall", "f1"):
            v = r[k] if k in ("labels", "dets", "matched") else round(r[k], 4)
            L.append(dict(nms_free=nf, model=m, section="sweep", cls=r["cls"], iou=r["iou"], conf=r["conf"], metric=k, value=v))
    for (cls, iou), b in res["best"].items():
        for k in ("best_f1", "best_conf", "precision", "recall"):
            v = b[k]
            L.append(dict(nms_free=nf, model=m, section="best", cls=cls, iou=iou, conf="",
                          metric=k, value="" if v is None else round(v, 4)))
    per, _ = _te_miss_table(res["miss"])
    for cls in sorted(per):
        for g in _TE_GROUPS:
            L.append(dict(nms_free=nf, model=m, section="miss", cls=cls, iou="", conf="", metric=g, value=per[cls][g]))
    if res["val"]:
        for cls, (m50, m5095) in res["val"].items():
            L.append(dict(nms_free=nf, model=m, section="val", cls=cls, iou="", conf="", metric="map50", value=round(m50, 4)))
            L.append(dict(nms_free=nf, model=m, section="val", cls=cls, iou="", conf="", metric="map50_95", value=round(m5095, 4)))
    return L


def _te_paste_line(res, iou):
    """ready-to-paste CFG['merge']['conf'] numbers from the best-F1 confidence at this IoU"""
    parts, none = [], []
    for c in res["present"]:
        bc = res["best"][(c, iou)]["best_conf"]
        if bc is None:
            none.append(c)
        else:
            parts.append(f'"{c}": {bc:.2f}')
    s = "{" + ", ".join(parts) + "}"
    if none:
        s += f"   (no match at any conf: {', '.join(none)} - keep the old value)"
    return s


def _te_summary_text(results, ious):
    f = lambda v: "  -  " if v is None else f"{v:5.2f}"
    L = ["COMPARE SUMMARY", "",
         "Best F1 over the conf grid. 'conf' is the confidence where F1 is best (* = at the edge of the grid: widen it).",
         "Labels of the test street are INCOMPLETE (real cracks without a label count as false positives) and crack boxes",
         "are loose: precision is too low and IoU 0.5 is too strict. Read IoU 0.3 and check with `review`.", ""]
    for res in results:
        st = res["stats"]
        L.append(f"MODEL {res['tag']}   ({res['weights']})" + ("   [end-to-end, NMS-free: iou setting has no effect]" if res.get("nms_free") else ""))
        L.append(f"  TEST SET: {st['images_used']} images, {st['no_label_file']} without label file, "
                 f"{res['images_with_labels']} with labels; labels per class: "
                 + ", ".join(f"{c} {res['labels_per_class'][c]}" for c in res["present"]))
        L.append(f"  images used {st['images_used']} of {st['images_found']} (unreadable {st['unreadable']}, no label file "
                 f"{st['no_label_file']}), labels of the scored classes {st['labels_kept']} of {st['labels_all']}, "
                 f"detections at conf {CFG['eval']['base_conf']}: {res['n_det']}")
        hdr = f"  {'class':<6}{'labels':>7} |"
        for i in ious:
            hdr += f" IoU {i:.2f}: {'F1':>5} {'conf':>6} {'P':>5} {'R':>5} |"
        if res["val"]:
            hdr += f" {'mAP50':>6} {'mAP50-95':>9}"
        L.append(hdr)
        for cls in res["present"] + ["ALL"]:
            b0 = res["best"][(cls, ious[0])]
            line = f"  {cls:<6}{b0['labels']:>7} |"
            for i in ious:
                b = res["best"][(cls, i)]
                cs = f(b["best_conf"]) if not b["edge"] or b["best_conf"] is None else f"{b['best_conf']:.2f}*"
                line += f"          {f(b['best_f1'])} {cs:>6} {f(b['precision'])} {f(b['recall'])} |"
            if res["val"]:
                v = res["val"].get(cls)
                line += f" {f(v[0]):>6} {f(v[1]):>9}" if v else f" {'-':>6} {'-':>9}"
            L.append(line)
        L.append("")
        per, med = _te_miss_table(res["miss"])
        L.append("  why labels are missed (model run at the lowest conf; per class, number of labels)")
        L.append(f"  {'class':<6}{'total':>6}  " + "  ".join(f"{g:>12}" for g in _TE_GROUPS))
        for cls in res["present"]:
            tot = sum(per[cls].values())
            L.append(f"  {cls:<6}{tot:>6}  " + "  ".join(f"{per[cls][g]:>12}" for g in _TE_GROUPS))
        for g in _TE_GROUPS:
            if g in med:
                L.append(f"  median label size {g:<13} n={med[g][0]:<5} {med[g][1]} x {med[g][2]} px")
        L.append("")
        L.append("  for CFG['merge']['conf'] (best-F1 confidence, check both lines):")
        for i in ious:
            L.append(f"    from IoU {i:.2f}: {_te_paste_line(res, i)}")
        L.append("")
    return "\n".join(L)


def cmd_compare(a):
    """compare - fair comparison of several trained models on the SAME labelled images of ONE street.
    READS  one or more weights (.pt) and either --images + --labels (folders of ONE street) or --data + --split.
           The model runs once per image at conf CFG['eval']['base_conf']; every other conf re-uses those detections.
    Also: bootstrap 95 % intervals over the images, a PAIRED difference of every model to the first one (is the gain
    real or noise?) and recall by label size (thin cracks), in compare_summary.txt, compare_ci.csv, compare_paired.csv,
    compare_size_recall.csv (--boot 0 switches this off).
    WRITES <out-dir>\\compare_table.csv (long format), compare_summary.txt (readable table: best F1 at IoU 0.5 and
           0.3, the conf where it is best, P and R there, miss groups), pr_sweep_<model>.csv and
           miss_analysis_<model>.csv per model. With --data it also runs ultralytics val (mAP50, mAP50-95).
    Matching: same class, greedy by confidence, IoU 0.5 and 0.3. Labels are NOT corrected.
    --labels-names: class order of the label files (a classes.txt path or the names). REQUIRED with --images/--labels
    (never guessed); with --data the names come from data.yaml. Every class id in the label files must be < number of names. Model classes are matched to label classes by NAME.
    Example: python damage_pipeline.py compare --weights D:\\runs\\y8s\\weights\\best.pt D:\\runs\\y11s\\weights\\best.pt --images D:\\data\\images\\record013 --labels D:\\data\\labels\\record013 --labels-names D00 D10 D20 D40 D50 --out-dir D:\\runs\\cmp"""
    e = CFG["eval"]
    classes = a.classes or e["compare_classes"]
    imgsz = a.imgsz or CFG["detect"]["imgsz"]
    img_dir, lab_dir, lnames, data_yaml = _te_resolve_inputs(a)
    files = _te_list_images(img_dir)
    if not files:
        sys.exit(f"[error] no images in {img_dir}")
    for w in a.weights:
        if not os.path.isfile(w):
            sys.exit(f"[error] weights not found: {w}")
    _te_check_label_ids(files, lab_dir, lnames)
    ensure_dir(a.out_dir)
    log(f"{len(files)} images, {len(a.weights)} model(s), classes {classes}, imgsz {imgsz}")
    used, results = set(), []
    for w in a.weights:
        tag = _te_model_tag(w, used)
        log(f"model {tag}: {w}")
        res = _te_eval_model(w, tag, files, lab_dir, lnames, classes, imgsz)
        st = res["stats"]
        funnel_print(f"  funnel {tag}: images", [("images in folder", st["images_found"]),
                                                  ("readable", st["images_found"] - st["unreadable"])])
        funnel_print(f"  funnel {tag}: labels", [("labels in files (known ids)", st["labels_all"]),
                                                   ("labels of the scored classes", st["labels_kept"])])
        if st["bad_label_lines"] or st["unknown_label_ids"]:
            log(f"  [note] label lines skipped: {st['bad_label_lines']} malformed, {st['unknown_label_ids']} unknown class id")
        if data_yaml:
            res["val"] = _te_yolo_val(w, data_yaml, a.split, imgsz)
        else:
            log("  no --data: ultralytics val (mAP) skipped")
        write_csv(os.path.join(a.out_dir, f"pr_sweep_{tag}.csv"), [_te_r3(r) for r in res["rows"]],
                  ["iou", "cls", "conf", "labels", "dets", "matched", "precision", "recall", "f1"])
        write_csv(os.path.join(a.out_dir, f"miss_analysis_{tag}.csv"), res["miss"], ["image", "cls", "group", "w", "h"])
        results.append(res)
    long_rows = [r for res in results for r in _te_long_rows(res)]
    write_csv(os.path.join(a.out_dir, "compare_table.csv"), long_rows,
              ["model", "section", "cls", "iou", "conf", "metric", "value", "nms_free"])
    text = _te_summary_text(results, e["ious"])
    boot_n = getattr(a, "boot", None)
    boot_text = _bs_report(results, a.out_dir, imgsz, boot_n)
    if boot_text:
        text += "\n" + boot_text
    with open(os.path.join(a.out_dir, "compare_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    log("\n" + text)
    log(f"wrote compare_table.csv, compare_summary.txt, compare_ci.csv, compare_paired.csv, compare_size_recall.csv, pr_sweep_*.csv, miss_analysis_*.csv in {a.out_dir}")
    return 0


def _te_add_eval_args(p):
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--images", default=None, help="folder of the labelled images of ONE street")
    p.add_argument("--labels", default=None, help="folder of the label txt files")
    p.add_argument("--data", default=None, help="data.yaml (instead of --images / --labels)")
    p.add_argument("--split", default="val", help="split of --data to use (default val)")
    p.add_argument("--labels-names", nargs="+", default=None, help="class order of the label files: classes.txt or names")
    p.add_argument("--classes", nargs="+", default=None, help="classes to score (default CFG['eval']['compare_classes'])")
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--boot", type=int, default=None, help="bootstrap resamples for the intervals (default 1000; 0 = off)")
    p.add_argument("--out-dir", required=True)


def register_compare(sub):
    p = sub.add_parser("compare", help="P / R / F1 per class of several weights on one labelled street",
                       description=cmd_compare.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _te_add_eval_args(p)
    p.set_defaults(func=cmd_compare)


# -----------------------------------------------------------------------------------------------------
# review: FP / FN picture sheets
# -----------------------------------------------------------------------------------------------------
def _te_review_scan(data, keep, thr, fp_min_conf):
    """FP = unmatched detection with conf >= fp_min_conf; FN = unmatched label. Returns (fps, fns, counts).
    fps = [(conf, file, cls, box, best IoU with any label of that class)]; fns = [(file, cls, box)]."""
    fps, fns = [], []
    cnt = Counter()
    for it in data:
        gt = [(c, b) for c, b in it["gt"] if c in keep]
        pr = [t for t in it["pr"] if t[0] in keep]
        pairs, used = _te_match(gt, pr, thr)
        matched = {i for i, _, _ in pairs}
        cnt["labels"] += len(gt)
        cnt["dets"] += len(pr)
        cnt["matched"] += len(pairs)
        for i, (c, s, b) in enumerate(pr):
            if i in matched:
                continue
            cnt["unmatched_dets"] += 1
            if s >= fp_min_conf:
                bi = max([_te_iou(b, gb) for gc, gb in gt if gc == c] or [0.0])
                fps.append((s, it["file"], c, b, bi))
        for j, (gc, gb) in enumerate(gt):
            if j not in used:
                fns.append((it["file"], gc, gb))
    cnt["fp_confident"] = len(fps)
    cnt["fn"] = len(fns)
    return fps, fns, cnt


def _te_review_select(fps, fns, n_fp, n_fn, seed):
    """most confident n_fp false positives; random n_fn missed labels (seeded)"""
    fps = sorted(fps, key=lambda t: -t[0])[:n_fp]
    if len(fns) > n_fn:
        rng = np.random.default_rng(seed)
        fns = [fns[i] for i in sorted(rng.choice(len(fns), n_fn, replace=False))]
    return fps, fns


def _te_tile(img, box, other, title):
    r = CFG["review"]
    h, w = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(box[2] - box[0], box[3] - box[1], r["tile_min_box"]) * (0.5 + r["tile_pad"])
    x1, y1, x2, y2 = int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, w)), int(min(cy + half, h))
    crop = img[y1:y2, x1:x2].copy()
    if crop.size == 0:                                   # box outside the image: grey tile, still counted
        crop = np.full((r["tile_size"], r["tile_size"], 3), 60, np.uint8)
    else:
        for b, col in ((box, (0, 255, 255)), (other, (0, 200, 0))):      # BGR: yellow = detection, green = label
            if b is not None:
                cv2.rectangle(crop, (int(b[0] - x1), int(b[1] - y1)), (int(b[2] - x1), int(b[3] - y1)), col, 2)
        crop = cv2.resize(crop, (r["tile_size"], r["tile_size"]))
    cv2.putText(crop, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(crop, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def _te_write_sheets(tiles, out_dir):
    r = CFG["review"]
    cols, rows = r["sheet_cols"], r["sheet_rows"]
    per = cols * rows
    for s0 in range(0, len(tiles), per):
        grp = tiles[s0:s0 + per]
        while len(grp) < per:
            grp.append(np.full_like(tiles[0], 60))
        img = np.vstack([np.hstack(grp[k * cols:(k + 1) * cols]) for k in range(rows)])
        sp = os.path.join(out_dir, f"sheet_{s0 // per + 1:02d}.jpg")
        if not imwrite_u(sp, img, [cv2.IMWRITE_JPEG_QUALITY, r["jpeg_quality"]]):
            sys.exit(f"[error] cannot write {sp}")
    return (len(tiles) + per - 1) // per


def _te_review_one(weights, out_dir, files, lab_dir, lnames, classes, a):
    r = CFG["review"]
    conf = a.conf if a.conf is not None else r["conf"]
    thr = a.iou if a.iou is not None else r["iou"]
    fp_min = a.fp_min_conf if a.fp_min_conf is not None else r["fp_min_conf"]
    n_fp = a.n_fp if a.n_fp is not None else r["n_fp"]
    n_fn = a.n_fn if a.n_fn is not None else r["n_fn"]
    seed = a.seed if a.seed is not None else CFG["train"]["seed"]
    imgsz = a.imgsz or CFG["detect"]["imgsz"]
    model = _te_load_model(weights)
    mnames = {i: n for i, n in _te_model_names(model).items()}
    keep = {c for c in classes if c in mnames.values()}
    if not keep:
        sys.exit(f"[error] model {weights} has none of the classes {classes}")
    log(f"{len(files)} images, classes {sorted(keep)}")
    data, st = _te_collect(files, lab_dir, lnames, keep, _te_make_predictor(model, imgsz, conf))
    fps, fns, cnt = _te_review_scan(data, keep, thr, fp_min)
    p, rc, _ = _te_prf(cnt["labels"], cnt["dets"], cnt["matched"])
    log(f"labels {cnt['labels']}, detections {cnt['dets']}, matched {cnt['matched']} at IoU {thr} "
        f"(precision {p:.2f}, recall {rc:.2f} at conf {conf})")
    fps, fns = _te_review_select(fps, fns, n_fp, n_fn, seed)
    funnel_print("false positives", [("detections", cnt["dets"]), ("not matched to a label", cnt["unmatched_dets"]),
                                     (f"conf >= {fp_min}", cnt["fp_confident"]), ("shown (--n-fp)", len(fps))])
    funnel_print("missed labels", [("labels", cnt["labels"]), ("not found", cnt["fn"]), ("shown (--n-fn)", len(fns))])
    if st["unreadable"] or st["no_label_file"]:
        log(f"  [note] images unreadable {st['unreadable']}, images without label file {st['no_label_file']}")
    ensure_dir(out_dir)
    tiles, index, cache = [], [], {}
    items = [("FP", s, f, c, b, bi) for s, f, c, b, bi in fps] + [("FN", 0.0, f, c, b, None) for f, c, b in fns]
    skipped = 0
    for kind, s, f, c, b, bi in items:
        if f not in cache:
            cache = {f: imread_u(f)}
        img = cache[f]
        if img is None:
            skipped += 1
            log(f"  [skip] cannot read image again for a tile: {f}")
            continue
        n = len(tiles) + 1
        if kind == "FP":
            tiles.append(_te_tile(img, b, None, f"#{n} FP {c} conf {s:.2f}"))
        else:
            tiles.append(_te_tile(img, b, b, f"#{n} FN label {c} (not found)"))
        index.append(dict(tile=n, kind=kind, cls=c, conf=round(s, 2), image=os.path.basename(f), verdict="",
                          best_iou="" if bi is None else round(bi, 2)))
    nsheets = _te_write_sheets(tiles, out_dir) if tiles else 0
    write_csv(os.path.join(out_dir, "review.csv"), index, ["tile", "kind", "cls", "conf", "image", "verdict", "best_iou"])
    if skipped:
        log(f"  [note] {skipped} tiles skipped because the image could not be read")
    log(f"wrote {len(tiles)} tiles in {nsheets} sheets and review.csv in {out_dir}")
    log("verdict column: FP tiles = real_damage_not_labelled | model_wrong;  FN tiles = label_ok_model_missed | label_wrong."
        "  best_iou = overlap with the closest label of that class (0.1-0.5 = loose box, not a missing label).")


def cmd_review(a):
    """review - picture sheets of false positives (yellow box) and missed labels (green box), to check the LABELS by eye.
    READS  weights + --images and --labels of ONE street (or --data + --split); classes default D00 D10 D20 D40.
    WRITES <out-dir>\\sheet_01.jpg ... (9 tiles each) and review.csv (fill the 'verdict' column:
           FP: real_damage_not_labelled | model_wrong;  FN: label_ok_model_missed | label_wrong).
           With several weights each model gets its own sub-folder of out-dir.
    Same matching as `compare` (class-aware, greedy by confidence). --iou 0.3 hides the 'errors' that are only loose boxes.
    Example: python damage_pipeline.py review --weights D:\\runs\\y11s\\weights\\best.pt --images D:\\data\\images\\record013 --labels D:\\data\\labels\\record013 --labels-names D00 D10 D20 D40 D50 --out-dir D:\\runs\\review"""
    classes = a.classes or CFG["eval"]["compare_classes"]
    img_dir, lab_dir, lnames, _ = _te_resolve_inputs(a)
    files = _te_list_images(img_dir)
    if not files:
        sys.exit(f"[error] no images in {img_dir}")
    for w in a.weights:
        if not os.path.isfile(w):
            sys.exit(f"[error] weights not found: {w}")
    _te_check_label_ids(files, lab_dir, lnames)
    used = set()
    for w in a.weights:
        tag = _te_model_tag(w, used)
        out = a.out_dir if len(a.weights) == 1 else os.path.join(a.out_dir, tag)
        log(f"model {tag}: {w}")
        _te_review_one(w, out, files, lab_dir, lnames, classes, a)
    return 0


def register_review(sub):
    p = sub.add_parser("review", help="FP / FN picture sheets to check the labels by eye",
                       description=cmd_review.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _te_add_eval_args(p)
    p.add_argument("--conf", type=float, default=None, help="detections below this are ignored (CFG review.conf)")
    p.add_argument("--iou", type=float, default=None, help="match IoU (CFG review.iou)")
    p.add_argument("--fp-min-conf", type=float, default=None, help="only FPs at least this confident are shown")
    p.add_argument("--n-fp", type=int, default=None)
    p.add_argument("--n-fn", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=cmd_review)
# =====================================================================================================
# BLOCK 2b - `dataset-stats`: what is in the labelled data?   (prefix _ds)
#
# Why: before comparing YOLO versions you must know how many images and how many boxes of each class every
# labelled street (record) has, so that train / val / test records can be chosen without leakage and with enough
# cracks in the test street. Read only: nothing is changed.
# Needs from other blocks: log, ensure_dir, write_csv, imread_u (b0), _te_list_images, _te_read_names_file,
# _te_poly_to_bbox (b2), CFG.
# =====================================================================================================
def _ds_read_label_file(path, n_names):
    """-> (list of (class_id, w, h) normalised, number of bad lines). A missing file = no boxes (background)."""
    boxes, bad = [], 0
    if not os.path.isfile(path):
        return None, 0
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for raw in f.read().splitlines():
            p = raw.split()
            if not p:
                continue
            try:
                cid = int(p[0])
                vals = [float(v) for v in p[1:]]
            except ValueError:
                bad += 1
                continue
            if cid < 0 or cid >= n_names or len(vals) < 4:
                bad += 1
                continue
            if len(vals) > 4:
                bb = _te_poly_to_bbox(vals)
                if bb is None:
                    bad += 1
                    continue
                vals = list(bb)
            boxes.append((cid, abs(vals[2]), abs(vals[3])))
    return boxes, bad


def cmd_dataset_stats(a):
    """dataset-stats - how many images and boxes of each class has every labelled record (street)?

    READS  <data-root>\\images\\<record>\\*.jpg and <data-root>\\labels\\<record>\\*.txt (the layout `prepare` uses)
           and the classes.txt of the labels (--src-classes). Nothing is written except the csv.
    PRINTS per record: images, images with at least one box, images without a label file or with an empty one
           (background), boxes per class, and for the crack classes the median box size and the share of THIN boxes
           (short side below --thin-px pixels at --imgsz): thin boxes are the ones YOLO misses.
    WRITES <out-dir>\\dataset_stats.csv (same table) if --out-dir is given.
    HOW TO READ  a test street needs at least ~100 boxes of the class you care about (cracks) for a recall figure
           with an interval of about +-10 points; fewer = the numbers jump around. Records in train and test must
           never be the same street.
    OR     --lists train.txt val.txt   (the lists of a data.yaml): one row per list and country / folder.
    Example: python damage_pipeline.py dataset-stats --data-root D:\\data\\yolo_dataset --src-classes D:\\data\\yolo_dataset\\classes.txt --out-dir D:\\data\\stats
    """
    if not a.lists and not a.data_root:
        sys.exit("give --data-root (folders images\\<record>, labels\\<record>) or --lists (text files with one image path per line)")
    root = a.data_root
    if not a.lists and not os.path.isdir(os.path.join(root, "images")):
        sys.exit(f"{root}\\images not found: --data-root must contain images\\<record> and labels\\<record>")
    names = _te_read_names_file(a.src_classes)
    thin = a.thin_px
    imgsz = a.imgsz if a.imgsz is not None else CFG["train"]["imgsz"]
    group = CFG["classes"]["group"]
    crack_ids = [i for i, n in enumerate(names) if group.get(n) in ("linear", "alligator")]
    # groups: name -> [(image path, label path)]
    groups = {}
    if a.lists:
        for lp in a.lists:
            if not os.path.isfile(lp):
                sys.exit(f"--lists {lp} not found")
            with open(lp, encoding="utf-8-sig", errors="replace") as f:
                for raw in f.read().splitlines():
                    p = raw.strip()
                    if not p:
                        continue
                    parts = p.replace("\\", "/").split("/")
                    # '.../Japan/Japan/train/images/x.jpg' -> group 'Japan' (4th from the end); else the parent folder
                    g = parts[-4] if len(parts) >= 4 and parts[-2] == "images" else parts[-2] if len(parts) > 1 else "?"
                    g = f"{os.path.basename(lp)}:{g}"
                    lab = _te_swap_images_labels(p)
                    lab = (os.path.splitext(lab)[0] + ".txt") if lab else os.path.splitext(p)[0] + ".txt"
                    groups.setdefault(g, []).append((p, lab))
        if not groups:
            sys.exit("the list files are empty")
    else:
        recs = a.records or sorted(d for d in os.listdir(os.path.join(root, "images"))
                                   if os.path.isdir(os.path.join(root, "images", d)))
        if not recs:
            sys.exit(f"no record folders in {root}\\images")
        for rec in recs:
            img_dir = os.path.join(root, "images", rec)
            if not os.path.isdir(img_dir):
                log(f"  [skipped] record '{rec}' has no image folder")
                continue
            lab_dir = os.path.join(root, "labels", rec)
            groups[rec] = [(fp, os.path.join(lab_dir, os.path.splitext(os.path.basename(fp))[0] + ".txt"))
                           for fp in _te_list_images(img_dir)]
    rows, tot = [], Counter()
    all_crack_sizes = []
    for rec, pairs in groups.items():
        files = pairs
        cnt, n_lab, n_empty, n_nofile, n_bad = Counter(), 0, 0, 0, 0
        sizes = []
        for fp, lp_ in pairs:
            bx, bad = _ds_read_label_file(lp_, len(names))
            n_bad += bad
            if bx is None:
                n_nofile += 1
                continue
            if not bx:
                n_empty += 1
                continue
            n_lab += 1
            for cid, w, h in bx:
                cnt[cid] += 1
                if cid in crack_ids:
                    sizes.append((w, h))
        row = dict(record=rec, images=len(files), with_boxes=n_lab, empty_label=n_empty, no_label_file=n_nofile,
                   bad_lines=n_bad)
        for i, n in enumerate(names):
            row[n] = cnt.get(i, 0)
            tot[n] += cnt.get(i, 0)
        row["crack_boxes"] = sum(cnt.get(i, 0) for i in crack_ids)
        if sizes:
            S = np.array(sizes)
            short = np.minimum(S[:, 0], S[:, 1]) * imgsz
            row["crack_median_w_px"] = f"{np.median(S[:, 0]) * imgsz:.0f}"
            row["crack_median_h_px"] = f"{np.median(S[:, 1]) * imgsz:.0f}"
            row["crack_thin_pct"] = f"{100.0 * float((short < thin).mean()):.0f}"
            all_crack_sizes += sizes
        else:
            row["crack_median_w_px"] = row["crack_median_h_px"] = row["crack_thin_pct"] = ""
        row["_n"] = len(files)
        rows.append(row)
    used = [n for n in names if tot[n] > 0]
    head = ["record", "images", "with_boxes", "empty_label", "no_label_file"] + used + ["crack_boxes", "crack_thin_pct"]
    lines = ["DATASET STATS (boxes per class; thin = short side < %g px at imgsz %d; crack classes: %s)" %
             (thin, imgsz, ", ".join(names[i] for i in crack_ids) or "none"), "",
             "".join(f"{h:>{max(8, len(h) + 2)}}" if i else f"{h:<16}" for i, h in enumerate(head))]
    for r in rows:
        lines.append("".join(f"{str(r.get(h, '')):>{max(8, len(h) + 2)}}" if i else f"{str(r.get(h, ''))[:15]:<16}"
                             for i, h in enumerate(head)))
    n_img = sum(r["images"] for r in rows)
    lines.append("-" * 70)
    lines.append("".join(f"{str(v):>{max(8, len(h) + 2)}}" if i else f"{v:<16}" for i, (h, v) in enumerate(
        zip(head, ["TOTAL", n_img, sum(r["with_boxes"] for r in rows), sum(r["empty_label"] for r in rows),
                   sum(r["no_label_file"] for r in rows)] + [tot[n] for n in used] +
            [sum(r["crack_boxes"] for r in rows), ""]))))
    bad = sum(r["bad_lines"] for r in rows)
    if bad:
        lines.append(f"\n[warning] {bad} label lines could not be read (bad class id or numbers): check them")
    few = [r["record"] for r in rows if r["crack_boxes"] < 100 and r["crack_boxes"] > 0]
    if few:
        lines.append(f"\nrecords with fewer than 100 crack boxes (too few for a stable crack recall as a test street): {', '.join(few)}")
    bg = sum(r["empty_label"] + r["no_label_file"] for r in rows)
    lines.append(f"\nbackground images (no box): {bg} of {n_img} ({100.0 * bg / max(1, n_img):.0f} %)")
    text = "\n".join(lines)
    log(text)
    if a.out_dir:
        ensure_dir(a.out_dir)
        write_csv(os.path.join(a.out_dir, "dataset_stats.csv"), [{k: v for k, v in r.items() if k != "_n"} for r in rows],
                  ["record", "images", "with_boxes", "empty_label", "no_label_file", "bad_lines"] + names +
                  ["crack_boxes", "crack_median_w_px", "crack_median_h_px", "crack_thin_pct"])
        with open(os.path.join(a.out_dir, "dataset_stats.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
        log(f"\nwritten: {os.path.join(a.out_dir, 'dataset_stats.csv')}, dataset_stats.txt")
    return 0


def register_dataset_stats(sub):
    p = sub.add_parser("dataset-stats", help="images and boxes per class for every labelled record (street)",
                       description=cmd_dataset_stats.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None, help="folder with images\\<record> and labels\\<record>")
    p.add_argument("--lists", nargs="+", default=None,
                   help="instead of --data-root: text files with one image path per line (train.txt, val.txt); the label "
                        "file is the same path with images -> labels and .txt; groups = country / folder")
    p.add_argument("--src-classes", required=True, help="classes.txt of the labels")
    p.add_argument("--records", nargs="+", default=None, help="only these records (default: all folders in images)")
    p.add_argument("--imgsz", type=int, default=None, help="size used for the pixel figures (default CFG train imgsz)")
    p.add_argument("--thin-px", type=float, default=12.0, help="a box with a short side below this (px) is thin")
    p.add_argument("--out-dir", default=None, help="write dataset_stats.csv / .txt here")
    p.set_defaults(func=cmd_dataset_stats)
# =====================================================================================================
# BLOCK 2c - uncertainty for `compare` (prefix _bs_): bootstrap CI over images, paired model difference,
# recall by box size. Why: on one street a difference of 0.02 F1 between two YOLO versions is usually noise;
# the literature compared versions without repeats. Here every number gets an interval, and two models are
# compared on the SAME resampled images.
# =====================================================================================================
CFG_ADD_BS = {
    "boot": {
        "n": 1000,                  # bootstrap resamples of the images (0 = off)
        "seed": 1,
        "size_bins_px": [6, 12, 24],   # short side of the label box in pixels AT THE MODEL imgsz: <6, 6-12, 12-24, >=24
        "alpha": 0.05,              # 0.05 = 95 % interval
    },
}


def _bs_per_image(data, cset, cf, thr):
    """one row (labels, detections, matches) per image, for the classes in cset at conf >= cf"""
    import numpy as np
    out = np.zeros((len(data), 3), dtype=np.int64)
    for k, it in enumerate(data):
        g = [(c, b) for c, b in it["gt"] if c in cset]
        d = [t for t in it["pr"] if t[0] in cset and t[1] >= cf]
        pairs, _ = _te_match(g, d, thr)
        out[k] = (len(g), len(d), len(pairs))
    return out


def _bs_metrics(sums):
    """sums (B, 3) of labels, detections, matches -> precision, recall, F1 arrays (0 where undefined)"""
    import numpy as np
    nl, nd, nm = sums[:, 0].astype(float), sums[:, 1].astype(float), sums[:, 2].astype(float)
    p = np.divide(nm, nd, out=np.zeros_like(nm), where=nd > 0)
    r = np.divide(nm, nl, out=np.zeros_like(nm), where=nl > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(nm), where=(p + r) > 0)
    return p, r, f


def _bs_interval(v, alpha):
    import numpy as np
    return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))


def _bs_size_bin(short_px, edges):
    for i, e in enumerate(edges):
        if short_px < e:
            return i
    return len(edges)


def _bs_bin_labels(edges):
    L = [f"<{edges[0]}"] + [f"{edges[i]}-{edges[i + 1]}" for i in range(len(edges) - 1)] + [f">={edges[-1]}"]
    return L


def _bs_size_recall(data, cls, cf, thr, imgsz, edges):
    """recall of one class per label-size bin: [(bin label, labels, found)]"""
    nb = len(edges) + 1
    n, f = [0] * nb, [0] * nb
    for it in data:
        g = [(c, b) for c, b in it["gt"] if c == cls]
        if not g:
            continue
        d = [t for t in it["pr"] if t[0] == cls and t[1] >= cf]
        _, used = _te_match(g, d, thr)
        sc = imgsz / max(it["w"], it["h"])
        for j, (_, b) in enumerate(g):
            k = _bs_size_bin(min(b[2] - b[0], b[3] - b[1]) * sc, edges)
            n[k] += 1
            f[k] += 1 if j in used else 0
    return list(zip(_bs_bin_labels(edges), n, f))


def _bs_report(results, out_dir, imgsz, n_boot=None, seed=None):
    """Writes compare_ci.csv, compare_paired.csv, compare_size_recall.csv; returns the text for the summary.
    Operating point of every model and class = its best-F1 confidence found by `compare` (per IoU)."""
    import numpy as np
    b = CFG["boot"]
    n_boot = b["n"] if n_boot is None else n_boot
    seed = b["seed"] if seed is None else seed
    if n_boot <= 0 or not results:
        return ""
    alpha, edges = b["alpha"], b["size_bins_px"]
    n_img = len(results[0]["data"])
    if any(len(r["data"]) != n_img for r in results):
        return "BOOTSTRAP skipped: the models were not evaluated on the same number of images."
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_img, size=(n_boot, n_img))
    ious = CFG["eval"]["ious"]
    ci_rows, pair_rows, size_rows, L = [], [], [], []
    L += ["BOOTSTRAP (%d resamples of the %d images, %d %% interval; operating point = best-F1 conf of each model/class)"
          % (n_boot, n_img, round(100 * (1 - alpha))),
          "  An interval is the plausible range of the number on a NEW street of this kind. If two models' intervals",
          "  overlap strongly, do not call one better. The paired table below is the proper test.", ""]
    boot = {}                                              # (tag, cls, iou) -> (P, R, F1 arrays, point (p, r, f1), conf)
    for res in results:
        for iou in ious:
            for cls in res["present"] + ["ALL"]:
                bst = res["best"][(cls, iou)]
                if bst["best_conf"] is None:
                    continue
                cset = set(res["present"]) if cls == "ALL" else {cls}
                per = _bs_per_image(res["data"], cset, bst["best_conf"], iou)
                p, r, f = _bs_metrics(per[idx].sum(axis=1))
                pt = _te_prf(*[int(per[:, k].sum()) for k in (0, 1, 2)])
                boot[(res["tag"], cls, iou)] = (p, r, f, pt, bst["best_conf"])
                for name, arr, v in (("precision", p, pt[0]), ("recall", r, pt[1]), ("f1", f, pt[2])):
                    lo, hi = _bs_interval(arr, alpha)
                    ci_rows.append(dict(model=res["tag"], cls=cls, iou=iou, conf=bst["best_conf"], metric=name,
                                        value=round(v, 4), lo=round(lo, 4), hi=round(hi, 4)))
    for iou in ious:
        L.append(f"IoU {iou:.2f}:  F1 [interval]   recall [interval]   precision [interval]   (conf)")
        for res in results:
            for cls in res["present"] + ["ALL"]:
                k = (res["tag"], cls, iou)
                if k not in boot:
                    continue
                p, r, f, pt, cf = boot[k]
                fl, fh = _bs_interval(f, alpha)
                rl, rh = _bs_interval(r, alpha)
                pl, ph = _bs_interval(p, alpha)
                L.append(f"  {res['tag']:<14}{cls:<5} F1 {pt[2]:.2f} [{fl:.2f}-{fh:.2f}]   R {pt[1]:.2f} [{rl:.2f}-{rh:.2f}]"
                         f"   P {pt[0]:.2f} [{pl:.2f}-{ph:.2f}]   (conf {cf:.2f})")
        L.append("")
    if len(results) > 1:
        base = results[0]["tag"]
        L.append(f"PAIRED DIFFERENCE to the first model ({base}), same resampled images; 'real' only if the interval excludes 0")
        for iou in ious:
            for res in results[1:]:
                for cls in res["present"] + ["ALL"]:
                    k0, k1 = (base, cls, iou), (res["tag"], cls, iou)
                    if k0 not in boot or k1 not in boot:
                        continue
                    for name, pos in (("f1", 2), ("recall", 1)):
                        d = boot[k1][pos] - boot[k0][pos]
                        pt = boot[k1][3][pos] - boot[k0][3][pos]
                        lo, hi = _bs_interval(d, alpha)
                        verdict = "better" if lo > 0 else ("worse" if hi < 0 else "inside noise")
                        pair_rows.append(dict(model=res["tag"], baseline=base, cls=cls, iou=iou, metric=name,
                                              diff=round(pt, 4), lo=round(lo, 4), hi=round(hi, 4), verdict=verdict))
                        if name == "f1":
                            L.append(f"  IoU {iou:.2f} {res['tag']:<14}{cls:<5} dF1 {pt:+.3f} [{lo:+.3f}..{hi:+.3f}]  {verdict}")
            L.append("")
    thr = ious[-1]                                         # loose rule (label boxes of cracks are loose)
    L.append(f"RECALL BY LABEL SIZE (short side of the box in px at imgsz {imgsz}; IoU {thr}, best-F1 conf): thin cracks are the weak spot")
    L.append("  " + f"{'model':<14}{'class':<5}" + "".join(f"{x:>14}" for x in _bs_bin_labels(edges)))
    for res in results:
        for cls in res["present"]:
            bst = res["best"][(cls, thr)]
            if bst["best_conf"] is None:
                continue
            rows = _bs_size_recall(res["data"], cls, bst["best_conf"], thr, imgsz, edges)
            cells = []
            for lab, n, f in rows:
                size_rows.append(dict(model=res["tag"], cls=cls, iou=thr, size_bin_px=lab, labels=n, found=f,
                                      recall=round(f / n, 4) if n else ""))
                cells.append(f"{f / n:.2f} (n={n})" if n else "-")
            L.append("  " + f"{res['tag']:<14}{cls:<5}" + "".join(f"{c:>14}" for c in cells))
    L.append("")
    write_csv(os.path.join(out_dir, "compare_ci.csv"), ci_rows, ["model", "cls", "iou", "conf", "metric", "value", "lo", "hi"])
    write_csv(os.path.join(out_dir, "compare_paired.csv"), pair_rows,
              ["model", "baseline", "cls", "iou", "metric", "diff", "lo", "hi", "verdict"])
    write_csv(os.path.join(out_dir, "compare_size_recall.csv"), size_rows,
              ["model", "cls", "iou", "size_bin_px", "labels", "found", "recall"])
    return "\n".join(L)




# =====================================================================================================
# BLOCK 3 - `detect` (YOLO on the views) and `merge` (views -> panorama boxes -> filters -> combined.csv)
# Prefixes: _det_ (detect), _mrg_ (merge).  Ported from run_phase05.bat (yolo step) and merge_final.py.
# Grounding DINO is gone: manholes come only from the YOLO class D50.
# =====================================================================================================
CFG_ADD_B3 = {
    "detect": {
        "batch": 8,                            # images per YOLO call (only speed, never the result)
    },
    "merge": {
        "manhole_aspect_min": 0.0,             # drop manholes narrower than this width/height in the crop (0 = off)
        "manhole_aspect_max": 0.0,             # upper aspect limit (0 = off)
        "road_buckets": ["Cracks", "Potholes", "Manholes"],   # output classes the road-mask filter applies to
        "static_cell_deg": 2.0,                # static filter: size of one panorama cell, degrees
        "static_min_panos": 3,                 # static filter: never fewer than this many panoramas
        "manhole_evidence_conf": 0.25,         # weak D50 boxes at or above this score still decide pothole-vs-manhole
        "review_unsure_yes": ["Manholes"],     # review verdict '?' counts as yes for these output classes
        "review_radius_deg": 3.0,              # an object marked 'n' also removes same-class boxes within this angle
        "review_az_tol_deg": 1.5,              # review row <-> detection match: azimuth tolerance, degrees
        "review_score_tol": 6e-5,              # review row <-> detection match: score tolerance (csv has 4 decimals)
        "relabel_rdd": {"Potholes": "D40", "Manholes": "D50", "Cracks": "D00"},   # rdd code given to a hand-relabelled box
    },
}

_DET_BANDS = [("0.10-0.25", 0.10, 0.25), ("0.25-0.40", 0.25, 0.40), (">=0.40", 0.40, 1e9)]
_DET_EXT = (".jpg", ".jpeg", ".png")


# -----------------------------------------------------------------------------------------------------
# detect
# -----------------------------------------------------------------------------------------------------
def _det_to_np(t):
    """torch tensor or numpy array -> numpy array (torch is never imported here)."""
    if hasattr(t, "cpu"):
        t = t.cpu()
    if hasattr(t, "numpy"):
        t = t.numpy()
    return np.asarray(t)


def _det_result_rows(res):
    """one ultralytics result -> (crop path, [(cls_id, xc, yc, w, h, conf), ...]). Normalised xywh."""
    b = res.boxes
    if b is None or len(b) == 0:
        return res.path, []
    xywhn = _det_to_np(b.xywhn).reshape(-1, 4)
    conf = _det_to_np(b.conf).reshape(-1)
    cls = _det_to_np(b.cls).reshape(-1)
    rows = [(int(cls[i]), *(float(v) for v in xywhn[i]), float(conf[i])) for i in range(len(conf))]
    return res.path, rows


def _det_format_line(row):
    """same text format as yolo save_txt + save_conf (%g numbers): 'cls xc yc w h conf'."""
    return "%d %g %g %g %g %g" % row


def _det_run_model(weights, files, imgsz, conf, iou, max_det, batch, device):
    """The ONLY function that touches ultralytics. Yields one result object per image (stream=True)."""
    from ultralytics import YOLO          # lazy: heavy import
    model = YOLO(weights)
    kw = dict(source=list(files), stream=True, verbose=False, save=False, conf=conf, iou=iou,
              imgsz=imgsz, max_det=max_det, batch=batch)
    if device:
        kw["device"] = device
    e2e = False
    try:                                   # end-to-end (NMS-free) models ignore iou; never crash on this check
        e2e = bool(getattr(model.model.model[-1], "end2end", False))
    except Exception:
        pass
    yield {"names": model.names, "end2end": e2e}      # first item: model info
    # IMPORTANT: ultralytics may put a whole list of paths into ONE batch (it ignored `batch` on a real run: 3056 views
    # at once = 85 GiB on the GPU). So we call predict on small chunks ourselves; the result is the same, memory is small.
    step = max(1, int(batch))
    paths = list(files)
    for i in range(0, len(paths), step):
        kw["source"] = paths[i:i + step]
        for res in model.predict(**kw):
            yield res


def _det_write(results, names, labels_dir, files=None):
    """write one label file per image (empty file when nothing found).
    Returns (n_images, per class, per band, set of image stems that produced a label file)."""
    ensure_dir(labels_dir)
    per_class, per_band, n_img, seen = Counter(), Counter(), 0, set()
    file_stems = {os.path.splitext(os.path.basename(f))[0] for f in files} if files is not None else set()
    renamed = 0
    for res in results:
        path, rows = _det_result_rows(res)
        stem = os.path.splitext(os.path.basename(str(path)))[0]
        # some ultralytics versions do not return the real file name in res.path (e.g. 'image0.jpg'):
        # results come in the same order as the input list, so use the input name when res.path is not one of them
        if files is not None:
            if stem not in file_stems:
                if n_img < len(files):
                    if not renamed:
                        log(f"[note] result paths do not match the crop names (first: {os.path.basename(str(path))}): "
                            f"using the input order of the crops instead")
                    renamed += 1
                    stem = os.path.splitext(os.path.basename(files[n_img]))[0]
        with open(os.path.join(labels_dir, stem + ".txt"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(_det_format_line(r) + "\n")
                per_class[names[r[0]] if r[0] in names else f"id{r[0]}"] += 1
                for lab, lo, hi in _det_bands_iter():
                    if lo <= r[5] < hi:
                        per_band[lab] += 1
        n_img += 1
        seen.add(stem)
    return n_img, per_class, per_band, seen


def _det_bands_iter():
    return _DET_BANDS


def _det_names_list(names):
    """{id: name} -> list in class-id order; ids must be 0..n-1."""
    ids = sorted(int(k) for k in names)
    if ids != list(range(len(ids))):
        sys.exit(f"model class ids are not 0..n-1: {ids}")
    return [names[i] if i in names else names[str(i)] for i in ids]


def cmd_detect(a):
    """Run YOLO on the perspective views and write one label file per view.

    Reads : --weights (best.pt), --crops-dir (views made by `cut`, names <pano>__yaw..._pitch..._fov70.jpg)
    Writes: <out-dir>/labels/<view stem>.txt  lines 'cls xc yc w h conf' (normalised, like yolo save_txt+save_conf)
            <out-dir>/classes.txt             class names in class-id order (merge reads it)
    Confidence is LOW on purpose (CFG detect.conf): `merge` decides the real per-class thresholds.
    Also copies cut_info.json (from `cut`) so merge can check the crop size. Returns 1 if some crops got no label file
    (use --allow-missing to accept that).
    Example: python damage_pipeline.py detect --weights D:\\runs\\best.pt --crops-dir D:\\run\\crops --out-dir D:\\run\\yolo
    """
    cfg = CFG["detect"]
    imgsz = a.imgsz or cfg["imgsz"]
    conf = a.conf if a.conf is not None else cfg["conf"]
    iou = a.iou if a.iou is not None else cfg["iou"]
    max_det = a.max_det or cfg["max_det"]
    batch = a.batch or cfg["batch"]
    files = sorted(os.path.join(a.crops_dir, f) for f in os.listdir(a.crops_dir) if f.lower().endswith(_DET_EXT))
    if not files:
        sys.exit(f"no images in {a.crops_dir}")
    bad = [f for f in files if parse_tag(pano_stem(f)) is None]
    if bad:
        log(f"[warn] {len(bad)} view names do not look like <pano>__yaw..._pitch..._fov..: merge will skip their labels "
            f"(first: {os.path.basename(bad[0])})")
    log(f"YOLO on {len(files)} views, imgsz {imgsz}, conf {conf}, iou {iou}, max_det {max_det}")
    non_ascii = [f for f in files if not f.isascii()]
    if non_ascii:
        log(f"[warn] {len(non_ascii)} crop paths contain non-ASCII characters (first: {non_ascii[0]}): ultralytics reads "
            f"with cv2.imread and may skip them; the missing label files are counted at the end")
    gen = _det_run_model(a.weights, files, imgsz, conf, iou, max_det, batch, a.device)
    info = next(gen)
    names = info["names"]
    if info.get("end2end"):
        log("NOTE: end-to-end (NMS-free) model: the iou setting has no effect")
    name_list = _det_names_list(names)
    ensure_dir(a.out_dir)
    ci = os.path.join(a.crops_dir, "cut_info.json")
    if os.path.isfile(ci):
        shutil.copyfile(ci, os.path.join(a.out_dir, "cut_info.json"))
    else:
        log("[warn] no cut_info.json in the crops folder: merge will not be able to verify the crop size")
    with open(os.path.join(a.out_dir, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(name_list) + "\n")
    if name_list != CFG["classes"]["names"]:
        log(f"[warn] model classes {name_list} differ from CFG classes.names {CFG['classes']['names']} "
            f"(merge uses the model's list from classes.txt)")
    n_img, per_class, per_band, seen = _det_write(gen, {i: n for i, n in enumerate(name_list)},
                                            os.path.join(a.out_dir, "labels"), files=files)
    log(f"{n_img} views done, {sum(per_class.values())} boxes")
    log("per class: " + (", ".join(f"{k}={per_class[k]}" for k in name_list if per_class[k]) or "none"))
    log("per confidence band: " + ", ".join(f"{lab}={per_band[lab]}" for lab, _, _ in _DET_BANDS))
    log(f"labels: {os.path.join(a.out_dir, 'labels')}")
    missing = [f for f in files if pano_stem(f) not in seen]
    if missing:
        log(f"[ERROR] crops without a label file: {len(missing)} (first: {os.path.basename(missing[0])})")
        return 0 if a.allow_missing else 1
    log("crops without a label file: 0")
    return 0


def register_detect(sub):
    p = sub.add_parser("detect", help="run YOLO on the views (low confidence on purpose)")
    p.add_argument("--weights", required=True)
    p.add_argument("--crops-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--conf", type=float, default=None, help="default CFG detect.conf (low, merge decides)")
    p.add_argument("--iou", type=float, default=None)
    p.add_argument("--max-det", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--device", default=None, help="e.g. 0 or cpu (default: ultralytics decides)")
    p.add_argument("--allow-missing", action="store_true", help="do not fail if some crops got no label file")
    p.set_defaults(func=cmd_detect)


# -----------------------------------------------------------------------------------------------------
# merge: geometry helpers (seam aware: the panorama wraps at 0/360 degrees)
# -----------------------------------------------------------------------------------------------------
_MRG_PANO = {}       # panorama size from cut_info.json (set by cmd_merge); empty = use CFG


def _mrg_pw():
    return _MRG_PANO.get("w", CFG["pano_w"])


def _mrg_ph():
    return _MRG_PANO.get("h", CFG["pano_h"])


def _mrg_box_to_pano(x1, y1, x2, y2, cw, ch, fov, yaw, pitch):
    """crop-space box -> panorama: the centre, and an axis-aligned box built from 8 border points, unwrapped
    around the centre so a box over the 0/360 seam stays in one piece (x may leave [0, pano_w])."""
    PW, PH = _mrg_pw(), _mrg_ph()
    xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
    px = np.array([x1, xm, x2, x2, x2, xm, x1, x1, xm], dtype=float)
    py = np.array([y1, y1, y1, ym, y2, y2, y2, ym, ym], dtype=float)
    X, Y = crop_pixel_to_pano_pixel(px, py, cw, ch, fov, yaw, pitch, PW, PH)
    cx, cy = float(X[-1]), float(Y[-1])
    d = ((X - cx + PW / 2) % PW) - PW / 2
    return cx, cy, cx + float(d.min()), float(Y.min()), cx + float(d.max()), float(Y.max())


def _mrg_make_cand(pano, cls, grp, score, source, crop_name, box_crop, cw, ch, fov, yaw, pitch, rdd=""):
    x1, y1, x2, y2 = box_crop
    cx, cy, bx1, by1, bx2, by2 = _mrg_box_to_pano(x1, y1, x2, y2, cw, ch, fov, yaw, pitch)
    bw, bh = x2 - x1, y2 - y1
    return {
        "pano": pano, "cls": cls, "grp": grp, "score": score, "source": source, "crop": crop_name, "rdd": rdd,
        "cx": cx, "cy": cy, "x1": bx1, "y1": by1, "x2": bx2, "y2": by2,
        "bw": bw, "bh": bh, "aspect": (bw / bh) if bh > 0 else 0.0, "n_views": 1,
    }


def _mrg_lat(y):
    return 90.0 - y / _mrg_ph() * 180.0


def _mrg_ang_dist(a, b):
    """great-circle distance in degrees between two box centres (seam-safe)."""
    PW = _mrg_pw()
    lo1, la1 = a["cx"] / PW * 2 * math.pi, math.radians(_mrg_lat(a["cy"]))
    lo2, la2 = b["cx"] / PW * 2 * math.pi, math.radians(_mrg_lat(b["cy"]))
    c = math.sin(la1) * math.sin(la2) + math.cos(la1) * math.cos(la2) * math.cos(lo1 - lo2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _mrg_box_iou(a, b):
    PW = _mrg_pw()
    k = round((a["cx"] - b["cx"]) / PW)          # shift b next to a across the seam
    bx1, bx2 = b["x1"] + k * PW, b["x2"] + k * PW
    iw = min(a["x2"], bx2) - max(a["x1"], bx1)
    ih = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / ua if ua > 0 else 0.0


def _mrg_inside_frac(a, b):
    """share of box a that lies inside box b (seam-safe)."""
    PW = _mrg_pw()
    k = round((a["cx"] - b["cx"]) / PW)
    bx1, bx2 = b["x1"] + k * PW, b["x2"] + k * PW
    iw = min(a["x2"], bx2) - max(a["x1"], bx1)
    ih = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    area = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    return (iw * ih / area) if (iw > 0 and ih > 0 and area > 0) else 0.0


def _mrg_static_cells(cands, frac):
    """Indices of detections that sit at the SAME panorama position in many different panoramas (things fixed to
    the vehicle: roof edge, mirror, nadir blind spot). Per class group the panorama is cut into cells; a box is
    'static' if the 3x3 cells around it hold boxes from at least max(static_min_panos, frac * n_panos) panoramas.
    Caveat: if the van stood still, a real object also stays put (every rejection is in --rejected-out)."""
    cell_deg, min_panos = CFG["merge"]["static_cell_deg"], CFG["merge"]["static_min_panos"]
    if frac <= 0 or not cands:
        return set()
    n_panos = len({c["pano"] for c in cands})
    need = max(min_panos, frac * n_panos)
    ncol = int(round(360 / cell_deg))

    def cell(c):
        az = (c["cx"] / _mrg_pw()) * 360.0
        return int(az // cell_deg) % ncol, int((_mrg_lat(c["cy"]) + 90) // cell_deg)

    panos_in = defaultdict(set)
    for c in cands:
        i, j = cell(c)
        panos_in[(c["grp"], i, j)].add(c["pano"])
    flagged = set()
    for k, c in enumerate(cands):
        i, j = cell(c)
        seen = set()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                seen |= panos_in.get((c["grp"], (i + di) % ncol, j + dj), set())
        if len(seen) >= need:
            flagged.add(k)
    return flagged


def _mrg_road_fraction(c, m):
    """Share of the box that lies on road, from the mask array m (255 road, 0 not road, 128 not seen).
    Cells no view saw are ignored. None if nothing in the box was seen."""
    mh, mw = m.shape
    s = _mrg_pw() / mw
    xs = np.arange(int(np.floor(c["x1"] / s)), int(np.ceil(c["x2"] / s)) + 1) % mw
    y1 = int(np.clip(np.floor(c["y1"] / s), 0, mh - 1))
    y2 = int(np.clip(np.ceil(c["y2"] / s), 0, mh - 1))
    sub = m[y1:y2 + 1][:, xs]
    known = sub != 128
    if not known.any():
        return None
    return float((sub[known] == 255).mean())


def _mrg_dedup(cands, deg, iou_thr):
    """Greedy per (panorama, CLASS GROUP): highest score wins, the others within reach are absorbed (counted in
    n_views). Group = linear / alligator / pothole / manhole, so a crack box can not absorb an alligator box.
    Returns (kept, rejected pairs)."""
    if deg <= 0 and iou_thr <= 0:
        return list(cands), []
    groups = defaultdict(list)
    for c in cands:
        groups[(c["pano"], c["grp"])].append(c)
    kept, rejected = [], []
    for items in groups.values():
        items.sort(key=lambda c: -c["score"])
        keep = []
        for c in items:
            owner = None
            for k in keep:
                if (deg > 0 and _mrg_ang_dist(c, k) < deg) or (iou_thr > 0 and _mrg_box_iou(c, k) >= iou_thr):
                    owner = k
                    break
            if owner is None:
                keep.append(c)
            else:
                owner["n_views"] += 1
                rejected.append((c, f"duplicate_of_{owner['crop']}"))
        kept.extend(keep)
    return kept, rejected


def _mrg_ioa_filter(cands, rejected, same, cross):
    """Optional containment filter (off by default). Per panorama, among CRACK-group boxes (linear + alligator):
    a box with at least `same` of its area inside a higher-score box of the SAME class, or at least `cross` inside
    a higher-score box of ANOTHER crack class, is dropped. Literature: removes false positives but also true ones
    (mAP50 fell 0.59 -> 0.56), so judge it only with a labelled test (`compare`). Returns (kept, n_removed)."""
    if same <= 0 and cross <= 0:
        return list(cands), 0
    crack_grp = ("linear", "alligator")
    by_pano = defaultdict(list)
    for c in cands:
        if c["grp"] in crack_grp:
            by_pano[c["pano"]].append(c)
    drop = set()
    for items in by_pano.values():
        items.sort(key=lambda c: -c["score"])
        keep = []
        for c in items:
            host = None
            for k in keep:
                thr = same if k["rdd"] == c["rdd"] else cross
                if thr > 0 and _mrg_inside_frac(c, k) >= thr:
                    host = k
                    break
            if host is None or c.get("forced"):
                keep.append(c)
            else:
                drop.add(id(c))
                host["n_views"] += 1
                rejected.append((c, f"contained_in_{host['crop']}"))
    return [c for c in cands if id(c) not in drop], len(drop)


# -----------------------------------------------------------------------------------------------------
# merge: reading labels, review / corrections
# -----------------------------------------------------------------------------------------------------
_MRG_REASON_PREFIXES = ["review_no_other_view", "review_no", "duplicate_of", "off_road", "road_unseen", "road_no_mask",
                        "below_lat", "above_lat", "static_position", "pothole_on_manhole", "pothole_in_crack",
                        "manhole_aspect", "contained_in"]


def _mrg_reason_prefix(why):
    for p in _MRG_REASON_PREFIXES:
        if why.startswith(p):
            return p
    return why


def _mrg_group_bucket_maps():
    """rdd class / group names -> bucket, and bucket -> first group (used by the review part)."""
    gmap, bmap = CFG["classes"]["group"], CFG["classes"]["bucket"]
    to_bucket = {k: bmap[g] for k, g in gmap.items()}
    for b in bmap.values():
        to_bucket[b] = b
    bucket_group = {}
    for g, b in bmap.items():
        bucket_group.setdefault(b, g)
    return to_bucket, bucket_group


def _mrg_load_classes(path):
    with open(path, encoding="utf-8-sig") as f:
        return [line.strip() for line in f if line.strip()]


def _mrg_read_labels(labels_dir, classes, cw, ch, conf_map, drop_rdd, fov_override=None):
    """label files -> (cands, all_raw, stats). Every row not turned into a candidate is counted by reason."""
    gmap, bmap = CFG["classes"]["group"], CFG["classes"]["bucket"]
    st = Counter()
    dropped_by_class, unknown_by_class, below_by_class = Counter(), Counter(), Counter()
    cands, all_raw = [], []
    for fname in sorted(os.listdir(labels_dir)):
        if not fname.endswith(".txt"):
            continue
        parsed = parse_tag(os.path.splitext(fname)[0])
        if parsed is None:
            log(f"  [warn] could not parse YOLO filename: {fname}")
            st["files_unparsable"] += 1
            continue
        st["files"] += 1
        base, yaw, pitch, fov = parsed
        if fov_override is not None:
            fov = fov_override                  # the name only holds the integer fov
        with open(os.path.join(labels_dir, fname), encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                if len(parts) == 5:
                    st["no_conf"] += 1                  # label made without confidence: can not be used
                    continue
                try:
                    if len(parts) < 6:
                        raise ValueError
                    cls_id = int(parts[0])
                    xc, yc, bw, bh, conf = (float(v) for v in parts[1:6])
                except ValueError:
                    st["malformed"] += 1
                    continue
                st["rows"] += 1
                cls_name = classes[cls_id] if 0 <= cls_id < len(classes) else f"id{cls_id}"
                if cls_name in drop_rdd:
                    dropped_by_class[cls_name] += 1
                    continue
                grp = gmap.get(cls_name)
                if grp is None:
                    unknown_by_class[cls_name] += 1       # not in CFG classes.group: counted, never silent
                    continue
                bucket = bmap[grp]
                thr = conf_map.get(cls_name, conf_map["default"])
                box = ((xc - bw / 2) * cw, (yc - bh / 2) * ch, (xc + bw / 2) * cw, (yc + bh / 2) * ch)
                c = _mrg_make_cand(base, bucket, grp, conf, "yolo_rdd2022", fname, box, cw, ch, fov, yaw, pitch,
                                   rdd=cls_name)
                all_raw.append(c)                       # also the weak ones: reviews and manhole evidence
                if conf < thr:
                    below_by_class[cls_name] += 1
                    continue
                cands.append(c)
    st["dropped_rdd"] = sum(dropped_by_class.values())
    st["unknown"] = sum(unknown_by_class.values())
    st["below"] = sum(below_by_class.values())
    return cands, all_raw, st, dropped_by_class, unknown_by_class, below_by_class


def _mrg_read_review_rows(a):
    """review csv files + corrections csv -> list of rows with class, score, pano_image, az, verdict.
    Returns (rows, n_unknown_det_id)."""
    PW = _mrg_pw()
    rows, n_unk = [], 0
    for rp in a.review or []:
        with open(rp, newline="", encoding="utf-8-sig") as f:
            rows.extend(csv.DictReader(f))
    if a.corrections:
        if not a.corrections_from:
            sys.exit("--corrections needs --corrections-from (the merged CSV the det_id values come from)")
        with open(a.corrections_from, newline="", encoding="utf-8-sig") as f:
            src = {r["det_id"]: r for r in csv.DictReader(f)}
        with open(a.corrections, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                d = (r.get("det_id") or "").strip()
                if not d:
                    continue
                if d not in src:
                    log(f"  [warn] correction for unknown det_id {d}")
                    n_unk += 1
                    continue
                o = src[d]
                rows.append({"class": o["class"], "score": o["score"], "pano_image": o["pano_image"],
                             "az": f"{(float(o['pano_x']) / PW - 0.5) * 360.0:.1f}",
                             "verdict": r.get("verdict", "")})
    return rows, n_unk


def _mrg_apply_review(review_rows, all_raw, cands, rejected, unsure_yes):
    """Apply hand verdicts: 'n' removes the object, 'y' keeps it (even below a threshold / outside a filter),
    'pothole'/'manhole'/'crack' = right class. Later rows (corrections) override earlier ones (review).
    Returns (cands, no_objs, counters)."""
    PW = _mrg_pw()
    mc = CFG["merge"]
    to_bucket, bucket_group = _mrg_group_bucket_maps()
    to_cls = {"pothole": "Potholes", "potholes": "Potholes", "manhole": "Manholes",
              "manholes": "Manholes", "grate": "Manholes", "crack": "Cracks", "cracks": "Cracks"}
    cnt = Counter()
    no_objs, relabelled = [], []
    raw_by_pano = defaultdict(list)
    for c in all_raw:
        raw_by_pano[c["pano"]].append(c)
    for row in review_rows:
        g = to_bucket.get(row.get("class", ""))
        v = (row.get("verdict") or "").strip().lower()
        if not g or not v:
            continue
        target = to_cls.get(v)
        if target == g:
            v = "y"
        if target and target != g:
            yes = False                  # wrong class: remove it, and add the right one below
        elif v in ("y", "1", "yes"):
            yes = True
        elif v in ("n", "0", "no"):
            yes = False
        else:                            # '?'
            yes = g in unsure_yes
        s_rev, az_rev = float(row["score"]), float(row["az"])
        hits = [c for c in raw_by_pano.get(row["pano_image"], [])
                if c["cls"] == g and abs(round(c["score"], 4) - s_rev) < mc["review_score_tol"]
                and abs(((c["cx"] / PW - 0.5) * 360.0 - az_rev + 180) % 360 - 180) <= mc["review_az_tol_deg"]]
        if not hits:
            cnt["unmatched"] += 1
            continue
        for c in hits:
            if yes:
                c["forced"] = True
                c.pop("review_no", None)
                no_objs[:] = [o for o in no_objs if o is not c]
            else:
                c["review_no"] = True
                c.pop("forced", None)
                no_objs.append(c)
        if target and target != g:
            h = dict(hits[0])
            h.update(cls=target, grp=bucket_group[target], rdd=mc["relabel_rdd"][target], forced=True, n_views=1)
            h.pop("review_no", None)
            relabelled.append(h)
            cnt["relabel"] += 1
            cnt["relabel_" + target] += 1
        elif yes:
            cnt["yes"] += 1
        else:
            cnt["no"] += 1
    in_c = {id(c) for c in cands}
    cands = list(cands)
    cands.extend(c for c in all_raw if c.get("forced") and id(c) not in in_c)
    cands.extend(relabelled)
    for c in cands:
        if c.get("review_no") and not c.get("forced"):
            rejected.append((c, "review_no"))
    cands = [c for c in cands if not (c.get("review_no") and not c.get("forced"))]
    return cands, no_objs, cnt


# -----------------------------------------------------------------------------------------------------
# merge: filters
# -----------------------------------------------------------------------------------------------------
def _mrg_shape_horizon(cands, rejected, a_min, a_max, max_lat, min_lat):
    kept = []
    for c in cands:
        if c.get("forced"):
            kept.append(c)
            continue
        reason = None
        if c["grp"] == "manhole":
            if a_min > 0 and c["aspect"] < a_min:
                reason = f"manhole_aspect<{a_min}"
            elif a_max > 0 and c["aspect"] > a_max:
                reason = f"manhole_aspect>{a_max}"
        if reason is None and max_lat is not None and _mrg_lat(c["cy"]) > max_lat:
            reason = f"above_lat_{max_lat}"
        if reason is None and min_lat is not None and _mrg_lat(c["cy"]) < min_lat:
            reason = f"below_lat_{min_lat}"
        if reason:
            rejected.append((c, reason))
        else:
            kept.append(c)
    return kept


def _mrg_road_filter(kept, rejected, mask_dir, min_frac, buckets, unseen_drop):
    """Keep what lies on the road. One mask in memory at a time. Returns (kept, n_kept_unfiltered, n_no_mask_panos).
    A missing mask file counts as 'not seen': with unseen_drop the box is dropped as road_no_mask (own reason)."""
    by_pano = defaultdict(list)
    for i, c in enumerate(kept):
        if c["cls"] in buckets and not c.get("forced"):
            by_pano[c["pano"]].append(i)
    fr, no_mask_panos = {}, 0
    for pano, idxs in by_pano.items():
        p = os.path.join(mask_dir, f"{pano}_road.png")
        m = imread_u(p, cv2.IMREAD_GRAYSCALE) if os.path.exists(p) else None
        if m is None:
            if os.path.exists(p):
                log(f"  [warn] road mask exists but cannot be read: {p}")
            no_mask_panos += 1
            for i in idxs:
                fr[i] = "no_mask"
        else:
            for i in idxs:
                fr[i] = _mrg_road_fraction(kept[i], m)
        del m
    still, n_unfiltered = [], 0
    for i, c in enumerate(kept):
        if i in fr:
            f = fr[i]
            if f is None or f == "no_mask":
                if unseen_drop:
                    rejected.append((c, "road_no_mask" if f == "no_mask" else "road_unseen"))
                    continue
                n_unfiltered += 1
            elif f < min_frac:
                rejected.append((c, f"off_road_{f:.2f}"))
                continue
        still.append(c)
    return still, n_unfiltered, no_mask_panos


def _mrg_pothole_on_manhole(kept, all_raw, rejected, deg, iou, evidence_conf):
    # boxes already rejected by an earlier filter (road, static, latitude, review...) are NOT evidence
    """A pothole whose centre is near a manhole box (any view) is that manhole. Weak D50 boxes that did not pass the
    thresholds still count as evidence (score >= evidence_conf); if one decides, it joins the output.
    Returns (kept, n_pothole_removed, n_manholes_added_back, n_weak, n_weak_excluded).
    n_weak = weak manhole boxes that qualify as evidence by score; n_weak_excluded = of those, already rejected."""
    mh_by_pano = defaultdict(list)
    kept_ids = {id(c) for c in kept}
    rej_ids = {id(c) for c, _ in rejected}
    n_weak = n_weak_ex = 0
    for c in kept:
        if c["grp"] == "manhole":
            mh_by_pano[c["pano"]].append(c)
    for c in all_raw:
        if (c["grp"] == "manhole" and id(c) not in kept_ids and not c.get("review_no")
                and c["score"] >= evidence_conf):
            n_weak += 1
            if id(c) in rej_ids:
                n_weak_ex += 1
                continue
            mh_by_pano[c["pano"]].append(c)
    still, added, n_pom = [], [], 0
    for c in kept:
        if c["grp"] == "pothole" and not c.get("forced"):
            owner = None
            for m_ in mh_by_pano.get(c["pano"], []):
                if ((deg > 0 and _mrg_ang_dist(c, m_) < deg) or (iou > 0 and _mrg_box_iou(c, m_) >= iou)):
                    owner = m_
                    break
            if owner is not None:
                owner["n_views"] += 1
                if id(owner) not in kept_ids:           # the manhole alone was too weak: the pothole view confirms it
                    owner["from_pothole"] = True
                    kept_ids.add(id(owner))
                    added.append(owner)
                rejected.append((c, f"pothole_on_manhole_{owner['crop']}"))
                n_pom += 1
                continue
        still.append(c)
    return still + added, n_pom, len(added), n_weak, n_weak_ex


def _mrg_pothole_in_crack(kept, rejected, frac):
    """A pothole with at least `frac` of its box inside a crack box (bucket Cracks) is part of that crack."""
    cracks_by_pano = defaultdict(list)
    for c in kept:
        if c["cls"] == "Cracks":
            cracks_by_pano[c["pano"]].append(c)
    still, n = [], 0
    for c in kept:
        if c["grp"] == "pothole" and not c.get("forced"):
            host = next((k for k in cracks_by_pano.get(c["pano"], []) if _mrg_inside_frac(c, k) >= frac), None)
            if host is not None:
                rejected.append((c, f"pothole_in_crack_{host['rdd']}"))
                n += 1
                continue
        still.append(c)
    return still, n


# -----------------------------------------------------------------------------------------------------
# merge: command
# -----------------------------------------------------------------------------------------------------
_MRG_COLS = ["pano_image", "class", "score", "pano_x", "pano_y", "source", "det_id", "pano_x1", "pano_y1",
             "pano_x2", "pano_y2", "box_w_px", "box_h_px", "aspect", "crop_image", "n_views", "rdd_class"]
_MRG_REJ_COLS = ["pano_image", "class", "score", "pano_x", "pano_y", "aspect", "crop_image", "rdd_class", "reason"]


def _mrg_by_group(cands):
    return Counter(c["grp"] for c in cands)


def _mrg_conf_map(a):
    conf = dict(CFG["merge"]["conf"])
    if a.conf_json:
        txt = open(a.conf_json, encoding="utf-8").read() if os.path.isfile(a.conf_json) else a.conf_json
        try:
            conf.update({k: float(v) for k, v in json.loads(txt).items()})
        except (ValueError, AttributeError) as e:
            sys.exit(f"--conf-json is not a JSON object like {{\"D40\": 0.7}}: {e}")
    if "default" not in conf:
        sys.exit("merge.conf needs a 'default' entry")
    return conf


def _mrg_crop_geometry(a):
    """crop size, and the fov to use instead of the (integer) fov in the names. Reads cut_info.json next to the labels
    folder; sets the panorama size from it. Exits if --crop-size disagrees."""
    _MRG_PANO.clear()
    ci = os.path.join(os.path.dirname(os.path.abspath(a.labels)), "cut_info.json")
    info = None
    if os.path.isfile(ci):
        try:
            with open(ci, encoding="utf-8-sig") as f:
                info = json.load(f)
        except ValueError as e:
            sys.exit(f"cannot read {ci}: {e}")
    if info is None:
        log(f"[warn] crop size not verified: no cut_info.json next to the labels folder; "
            f"using {a.crop_size or CFG['cut']['size']}")
        return (*parse_size(a.crop_size or CFG["cut"]["size"]), None)
    size = info["size"]
    if a.crop_size and parse_size(a.crop_size) != parse_size(size):
        sys.exit(f"--crop-size {a.crop_size} disagrees with {ci} (size {size}): the views were cut at {size}")
    if info.get("pano_w") and info.get("pano_h"):
        _MRG_PANO.update(w=int(info["pano_w"]), h=int(info["pano_h"]))
        if (_MRG_PANO["w"], _MRG_PANO["h"]) != (CFG["pano_w"], CFG["pano_h"]):
            log(f"[note] panorama size {_MRG_PANO['w']}x{_MRG_PANO['h']} from cut_info.json (CFG says "
                f"{CFG['pano_w']}x{CFG['pano_h']})")
    fov = info.get("fov")
    fov_override = None
    if fov is not None and float(fov) != int(float(fov)):
        fov_override = float(fov)
        log(f"[note] fov {fov} from cut_info.json is not an integer: used for the geometry (names only hold {int(float(fov))})")
    log(f"crop size {size} verified with cut_info.json")
    return (*parse_size(size), fov_override)


def _mrg_pick(opt, key):
    """command line value if given, else CFG['merge'][key]."""
    return opt if opt is not None else CFG["merge"][key]


def cmd_merge(a):
    """Views -> panorama boxes -> filters -> combined.csv (one row per object, panorama pixels).

    Reads : <labels> label files from `detect` (+ classes.txt next to them), optional road masks <pano>_road.png,
            optional hand review csv files / corrections csv.
    Writes: --out (combined.csv: pano_image,class,score,pano_x,pano_y,source,det_id,pano_x1..pano_y2,box_w_px,
            box_h_px,aspect,crop_image,n_views,rdd_class); --rejected-out (every dropped box with the reason).
    Order of steps: class score thresholds -> review verdicts -> shape/horizon -> road mask -> static position ->
    pothole-on-manhole -> pothole-in-crack -> duplicates (same panorama, same class GROUP) -> review other views.
    Example: python damage_pipeline.py merge --labels D:\\run\\yolo\\labels --road-mask-dir D:\\run\\road_masks --out D:\\run\\combined.csv --rejected-out D:\\run\\rejected.csv
    """
    mc = CFG["merge"]
    if not os.path.isdir(a.labels):
        sys.exit(f"labels folder not found: {a.labels}")
    cls_path = a.classes or os.path.join(os.path.dirname(os.path.abspath(a.labels)), "classes.txt")
    if not os.path.isfile(cls_path):
        sys.exit(f"classes.txt not found: {cls_path} (written by `detect`; or give --classes)")
    classes = _mrg_load_classes(cls_path)
    cw, ch, fov_override = _mrg_crop_geometry(a)
    conf_map = _mrg_conf_map(a)
    drop_rdd = set(mc["drop_rdd"]) if a.drop_rdd is None else {c.strip() for c in a.drop_rdd.split(",") if c.strip()}
    dedup_deg, dedup_iou = _mrg_pick(a.dedup_deg, "dedup_deg"), _mrg_pick(a.dedup_iou, "dedup_iou")
    min_lat, max_lat = _mrg_pick(a.min_lat, "min_lat"), _mrg_pick(a.max_lat, "max_lat")
    static_frac = _mrg_pick(a.static_frac, "static_frac")
    static_groups = set(mc["static_groups"]) if a.static_groups is None else \
        {c.strip() for c in a.static_groups.split(",") if c.strip()}
    pom_deg, pom_iou = _mrg_pick(a.pothole_on_manhole_deg, "pothole_on_manhole_deg"), \
        _mrg_pick(a.pothole_on_manhole_iou, "pothole_on_manhole_iou")
    pic_frac = _mrg_pick(a.pothole_in_crack_frac, "pothole_in_crack_frac")
    ioa_same, ioa_cross = _mrg_pick(getattr(a, "ioa_same", None), "ioa_same"), _mrg_pick(getattr(a, "ioa_cross", None), "ioa_cross")
    road_min = _mrg_pick(a.road_min_frac, "road_min_frac")
    unseen_drop = mc["road_unseen_drop"] if a.road_unseen_drop is None else a.road_unseen_drop
    road_buckets = set(mc["road_buckets"]) if a.road_classes is None else \
        {c.strip() for c in a.road_classes.split(",") if c.strip()}
    asp_min, asp_max = _mrg_pick(a.manhole_aspect_min, "manhole_aspect_min"), \
        _mrg_pick(a.manhole_aspect_max, "manhole_aspect_max")
    unsure_yes = set(mc["review_unsure_yes"]) if a.review_unsure_yes is None else \
        {c.strip() for c in a.review_unsure_yes.split(",") if c.strip()}
    rev_radius = _mrg_pick(a.review_radius_deg, "review_radius_deg")
    log("class score thresholds: " + ", ".join(f"{k}={v}" for k, v in sorted(conf_map.items())))
    log(f"drop_rdd {sorted(drop_rdd)}, dedup {dedup_deg} deg / IoU {dedup_iou}, latitude {min_lat}..{max_lat}, "
        f"static {static_frac} on {sorted(static_groups)}, road mask {a.road_mask_dir or 'off'}")

    rejected = []
    cands, all_raw, st, d_drop, d_unknown, d_below = _mrg_read_labels(a.labels, classes, cw, ch, conf_map, drop_rdd,
                                                                                fov_override)
    if st["files"] == 0:
        sys.exit(f"no usable label files in {a.labels}")
    pre = [("label rows read", st["rows"]),
           ("minus drop_rdd", st["rows"] - st["dropped_rdd"]),
           ("minus class not in CFG classes.group", st["rows"] - st["dropped_rdd"] - st["unknown"]),
           ("minus below class score threshold", len(cands))]

    # --- hand review ---
    review_rows, n_unk_id = _mrg_read_review_rows(a)
    no_objs, rcnt = [], Counter()
    if review_rows:
        cands, no_objs, rcnt = _mrg_apply_review(review_rows, all_raw, cands, rejected, unsure_yes)
        rcnt["unmatched"] += n_unk_id
    stages = [("raw (after score thresholds, review verdicts)", _mrg_by_group(cands))]

    # --- shape / horizon ---
    kept = _mrg_shape_horizon(cands, rejected, asp_min, asp_max, max_lat, min_lat)
    stages.append(("after shape/horizon filters", _mrg_by_group(kept)))

    # --- road mask ---
    n_unfiltered = n_nomask_panos = 0
    if a.road_mask_dir:
        kept, n_unfiltered, n_nomask_panos = _mrg_road_filter(kept, rejected, a.road_mask_dir, road_min,
                                                              road_buckets, unseen_drop)
        stages.append(("after road mask", _mrg_by_group(kept)))

    # --- static position ---
    flagged = {k for k in _mrg_static_cells(kept, static_frac)
               if kept[k]["grp"] in static_groups and not kept[k].get("forced")}
    if flagged:
        rejected.extend((c, "static_position") for k, c in enumerate(kept) if k in flagged)
        kept = [c for k, c in enumerate(kept) if k not in flagged]
    stages.append(("after static-position filter", _mrg_by_group(kept)))

    # --- pothole on manhole ---
    n_pom = n_pom_added = n_weak = n_weak_ex = 0
    if pom_deg > 0 or pom_iou > 0:
        kept, n_pom, n_pom_added, n_weak, n_weak_ex = _mrg_pothole_on_manhole(
            kept, all_raw, rejected, pom_deg, pom_iou, mc["manhole_evidence_conf"])
    stages.append(("after pothole-on-manhole", _mrg_by_group(kept)))

    # --- pothole in crack ---
    n_pic = 0
    if pic_frac > 0:
        kept, n_pic = _mrg_pothole_in_crack(kept, rejected, pic_frac)
        stages.append(("after pothole-in-crack", _mrg_by_group(kept)))

    # --- duplicates ---
    kept, dup_rej = _mrg_dedup(kept, dedup_deg, dedup_iou)
    rejected.extend(dup_rej)
    stages.append(("after dedup (same panorama, same class group)", _mrg_by_group(kept)))

    # --- optional containment filter (cracks) ---
    n_ioa = 0
    if ioa_same > 0 or ioa_cross > 0:
        kept, n_ioa = _mrg_ioa_filter(kept, rejected, ioa_same, ioa_cross)
        stages.append((f"after containment filter ({ioa_same}/{ioa_cross})", _mrg_by_group(kept)))

    # --- 'n' objects: remove every view of them ---
    n_rev_removed = 0
    if no_objs:
        still = []
        for c in kept:
            if not c.get("forced") and any(o["pano"] == c["pano"] and o["cls"] == c["cls"]
                                            and _mrg_ang_dist(o, c) < rev_radius for o in no_objs):
                rejected.append((c, "review_no_other_view"))
                n_rev_removed += 1
                continue
            still.append(c)
        kept = still
        stages.append(("after review corrections", _mrg_by_group(kept)))

    kept.sort(key=lambda c: (c["pano"], c["cls"], -c["score"]))
    for i, c in enumerate(kept, 1):
        c["det_id"] = f"D{i:05d}"

    out_rows = [{"pano_image": c["pano"], "class": c["cls"], "score": f"{c['score']:.4f}", "pano_x": f"{c['cx']:.1f}",
                 "pano_y": f"{c['cy']:.1f}", "source": c["source"], "det_id": c["det_id"],
                 "pano_x1": f"{c['x1']:.1f}", "pano_y1": f"{c['y1']:.1f}", "pano_x2": f"{c['x2']:.1f}",
                 "pano_y2": f"{c['y2']:.1f}", "box_w_px": f"{c['bw']:.1f}", "box_h_px": f"{c['bh']:.1f}",
                 "aspect": f"{c['aspect']:.2f}", "crop_image": c["crop"], "n_views": c["n_views"],
                 "rdd_class": c["rdd"]} for c in kept]
    write_csv(a.out, out_rows, _MRG_COLS)
    if a.rejected_out:
        write_csv(a.rejected_out, [{"pano_image": c["pano"], "class": c["cls"], "score": f"{c['score']:.4f}",
                                    "pano_x": f"{c['cx']:.1f}", "pano_y": f"{c['cy']:.1f}",
                                    "aspect": f"{c['aspect']:.2f}", "crop_image": c["crop"], "rdd_class": c["rdd"],
                                    "reason": why} for c, why in rejected], _MRG_REJ_COLS)

    # --- report: funnel (total), by group, reasons ---
    log("")
    funnel_print("MERGE funnel (all classes)", pre + [(l, sum(cn.values())) for l, cn in stages])
    groups = list(dict.fromkeys(CFG["classes"]["group"].values()))
    log("\n" + f"{'stage':50s}" + "".join(f"{g:>11s}" for g in groups) + f"{'total':>8s}")
    for label, cn in stages:
        log(f"{label:50s}" + "".join(f"{cn.get(g, 0):>11d}" for g in groups) + f"{sum(cn.values()):>8d}")
    log("\nRows removed before the funnel's raw stage:")
    log(f"  drop_rdd {sorted(drop_rdd)}: " + (", ".join(f"{k}={v}" for k, v in sorted(d_drop.items())) or "none"))
    log("  class not in CFG classes.group: " + (", ".join(f"{k}={v}" for k, v in sorted(d_unknown.items())) or "none"))
    log("  below class score threshold: " + (", ".join(f"{k}={v}" for k, v in sorted(d_below.items())) or "none"))
    reasons = Counter((_mrg_reason_prefix(why), c["grp"]) for c, why in rejected)
    log("\nRejections by reason (filters after the score thresholds):")
    if reasons:
        for pre_, n in sorted(Counter(_mrg_reason_prefix(w) for _, w in rejected).items(), key=lambda kv: -kv[1]):
            per_g = ", ".join(f"{g}={reasons[(pre_, g)]}" for g in groups if reasons[(pre_, g)])
            log(f"  {pre_:24s}{n:7d}   ({per_g})")
    else:
        log("  none")
    funnel_print("\nManhole evidence for the pothole-vs-manhole rule",
                 [("weak manhole boxes (score >= evidence_conf, not kept)", n_weak),
                  ("minus already rejected by an earlier filter (excluded)", n_weak - n_weak_ex)])
    log(f"\nPotholes reassigned to a manhole at the same spot: {n_pom} "
        f"(weak manholes added back by that rule: {n_pom_added})")
    if pic_frac > 0:
        log(f"Potholes inside a crack box (counted as the crack): {n_pic}")
    if ioa_same > 0 or ioa_cross > 0:
        log(f"Crack boxes removed by the containment filter: {n_ioa}")
    if review_rows:
        log(f"Review/corrections: {rcnt['yes']} kept, {rcnt['no']} removed (+{n_rev_removed} other views), "
            f"{rcnt['relabel']} changed class (to Potholes {rcnt['relabel_Potholes']}, Manholes "
            f"{rcnt['relabel_Manholes']}, Cracks {rcnt['relabel_Cracks']}; rdd_class set to the class code), "
            f"{rcnt['unmatched']} rows NOT FOUND")
        if rcnt["unmatched"]:
            log("  [warn] rows not found: corrections only match the detect run they were made from (same scores).")
    if a.road_mask_dir:
        log(f"Road mask: {n_unfiltered} detections had no mask / unseen area and were kept unfiltered; "
            f"{n_nomask_panos} panoramas had NO mask file")
        if n_nomask_panos and unseen_drop:
            log("  [warn] with road_unseen_drop a panorama without a mask file loses ALL its detections (road_no_mask)")
    yc = Counter(c["rdd"] for c in kept)
    if yc:
        log("Kept by RDD class: " + ", ".join(f"{k}={v}" for k, v in sorted(yc.items())))
    if st["no_conf"]:
        log(f"[WARNING] {st['no_conf']} label lines had NO confidence value and were skipped (re-run `detect`).")
    if st["malformed"]:
        log(f"[WARNING] {st['malformed']} malformed label lines skipped")
    if st["files_unparsable"]:
        log(f"[WARNING] {st['files_unparsable']} label files skipped: name is not <pano>__yaw.._pitch.._fov..")
    log(f"\nWritten: {a.out}  ({len(kept)} detections)")
    if a.rejected_out:
        log(f"Rejected log: {a.rejected_out}  ({len(rejected)} rows)")
    return 0


def register_merge(sub):
    p = sub.add_parser("merge", help="views -> panorama boxes, class thresholds, duplicates, road mask (combined.csv)")
    p.add_argument("--labels", required=True, help="folder of label .txt files made by `detect`")
    p.add_argument("--classes", default=None, help="classes.txt (default: next to the labels folder)")
    p.add_argument("--crop-size", default=None, help="size of the views, default CFG cut.size")
    p.add_argument("--out", required=True)
    p.add_argument("--rejected-out", default=None, help="CSV with every dropped detection and the reason")
    p.add_argument("--conf-json", default=None,
                   help='override class thresholds: JSON text or file, e.g. {"D40": 0.7, "default": 0.3}')
    p.add_argument("--drop-rdd", default=None, help="comma list of RDD classes left out (default CFG; '' = none)")
    p.add_argument("--dedup-deg", type=float, default=None, help="0 disables this duplicate rule")
    p.add_argument("--dedup-iou", type=float, default=None, help="0 disables this duplicate rule")
    p.add_argument("--min-lat", type=float, default=None, help="drop boxes centred below this latitude (deg)")
    p.add_argument("--max-lat", type=float, default=None, help="drop boxes centred above this latitude (deg)")
    p.add_argument("--static-frac", type=float, default=None, help="0 = static filter off")
    p.add_argument("--static-groups", default=None, help="comma list of class groups, default CFG")
    p.add_argument("--road-mask-dir", default=None, help="folder of <pano>_road.png (255 road / 0 not / 128 not seen)")
    p.add_argument("--road-min-frac", type=float, default=None)
    p.add_argument("--road-classes", default=None, help="comma list of output classes (Cracks,Potholes,Manholes)")
    p.add_argument("--road-unseen-drop", dest="road_unseen_drop", action="store_true", default=None,
                   help="drop boxes in areas no view outlined (default from CFG)")
    p.add_argument("--keep-road-unseen", dest="road_unseen_drop", action="store_false",
                   help="keep boxes in unseen areas unfiltered")
    p.add_argument("--pothole-on-manhole-deg", type=float, default=None)
    p.add_argument("--pothole-on-manhole-iou", type=float, default=None)
    p.add_argument("--ioa-same", type=float, default=None, help="containment filter, same class (e.g. 0.8; 0 = off)")
    p.add_argument("--ioa-cross", type=float, default=None, help="containment filter, other crack class (e.g. 0.9; 0 = off)")
    p.add_argument("--pothole-in-crack-frac", type=float, default=None, help="0 = off")
    p.add_argument("--manhole-aspect-min", type=float, default=None)
    p.add_argument("--manhole-aspect-max", type=float, default=None)
    p.add_argument("--review", nargs="*", default=[], help="review_labels.csv files filled in by hand")
    p.add_argument("--review-unsure-yes", default=None, help="output classes where '?' counts as yes")
    p.add_argument("--review-radius-deg", type=float, default=None)
    p.add_argument("--corrections", default=None, help="CSV det_id,verdict (n / y / pothole / manhole / crack)")
    p.add_argument("--corrections-from", default=None, help="the merged CSV the det_id values come from")
    p.set_defaults(func=cmd_merge)


# =====================================================================================================
# BLOCK 4 - `masks`: one road mask PNG per panorama (255 road, 0 not road, 128 not seen)
# Ported from make_road_masks7.py (history v1..v7):
#   v1  per crop: Grounded-SAM outlines "road" and the negatives (sidewalk, curb, grass, car); per pixel the higher
#       score wins; small holes enclosed by road are filled; every crop pixel is pasted back into the panorama
#       with the same projection that cut it (majority vote where views overlap).
#   v5  cobblestone is asked as a SEPARATE question; a red cobblestone patch (not car, never grass) that is
#       narrow and mostly surrounded by road becomes road (cobble_inside_road). Green islands (road areas not
#       connected to the main road around the van) become red. Ground beyond a parked car (side of the van)
#       is not road. Disputed pixels (views disagree, less than about 2:1) take the neighbourhood majority.
#   v6  colour guard: red-brown (mulch / soil) or green pixels are never cobblestone.
#   v7  'sandwich' rule looks ALONG the street only (road ahead AND behind within sandwich_m metres); a cobblestone
#       strip that crosses the street becomes road, a wide square stays red. sandwich_m = 9 m is the user's final
#       value ('v7d is 9 m').
# The algorithm is unchanged. Magic numbers that were inside the functions are now named constants below.
# PRESETS: the old script (make_road_masks7.py) had its own defaults; they are not the same as CFG['masks'].
#   --preset v7d_like  = the old script's defaults (sandwich_m 4, cobble_ring 0.8, negatives without 'car', ...)
#   --preset current   = CFG['masks'] as it stands in this file (the default)
# Then `masks-compare` puts two mask folders side by side (and measures them against hand-painted masks).
# =====================================================================================================
CFG_ADD_MSK = {
    "masks": {
        # prompt of the separate cobblestone question (the first word must appear in the returned label)
        "cobble_prompt": "cobblestone",
        # preset used when --preset is not given
        "preset": "current",
        # png of the camera / van (white = van). Every road mask gets these pixels set to 0 (not road). None = off.
        # Made by `vehicle-mask` or painted by hand; any size (resized with nearest neighbour).
        "vehicle_mask": None,
        # vehicle-mask: only pixels below this latitude (degrees, negative = below the horizon) can be the van
        "vehicle_max_lat": -20.0,
        # vehicle-mask: the mask is grown by this many pixels (mask size) around the van (--grow / --margin)
        "vehicle_grow": 5,
        # vehicle-mask: plausible area of the van as a share of the whole panorama, [min, max] in percent; outside = warning
        "vehicle_area_share_range": [0.2, 6.0],
        # vehicle-mask: mask pixels above this latitude (degrees) are listed and warned about (road farther than ~3 m is harmful)
        "vehicle_warn_above_lat": -40.0,
        # vehicle-mask: how many panoramas are read (evenly spaced over the folder) and at which reduction
        "vehicle_n": 60, "vehicle_scale": 4,
        # vehicle-mask: fewer usable panoramas than this = warning (the result is not reliable)
        "vehicle_min_panos": 8,
        # vehicle-mask: a pixel is 'still' when its std over the panoramas divided by (mean + vehicle_rel_offset) is below
        # vehicle_rel_thr AND the std of its fine grain (g minus a blur of sigma vehicle_hp_sigma) is below vehicle_hp_thr
        # grey levels: a van is identical down to the grain, road texture is not
        "vehicle_rel_thr": 0.15, "vehicle_hp_thr": 1.5, "vehicle_rel_offset": 15.0, "vehicle_hp_sigma": 1.2,
        # vehicle-mask: 'black' pixels (the part of the sphere the camera does not capture): mean below / std below
        "vehicle_black_mean": 12.0, "vehicle_black_std": 6.0,
        # vehicle-mask: OPTIONAL extra test, off (None) unless set or given as --still-grey: |grey - median| <= this in at
        # least vehicle_still_quantile of the panoramas
        "vehicle_still_grey": None, "vehicle_still_quantile": 0.9,
        # vehicle-mask clean-up: opening kernel (square), closing kernel (ellipse), both in mask pixels
        "vehicle_open_px": 3, "vehicle_close_px": 15,
        # vehicle-mask: keep only pieces that touch the black bottom band (grown by vehicle_black_dilate px) or reach the
        # last vehicle_bottom_rows rows: the van is attached to it, flat road far from it is not
        "vehicle_attach_to_black": True, "vehicle_black_dilate": 9, "vehicle_bottom_rows": 2,
        # vehicle-mask: rows are processed in blocks of this many rows when --still-grey is used (keeps memory small)
        "vehicle_block_rows": 64,
        # vehicle-mask-edit: grow default (0 = do not widen), preview jpg quality is the masks one
        "vehicle_edit_grow": 0,
    },
    # named sets of settings. A preset fills the defaults; an option on the command line still wins.
    "masks_presets": {
        # EXACTLY the defaults of the old make_road_masks7.py (every key written out, so editing CFG['masks'] never
        # changes this preset). Note: the old script did NOT ask for 'car' by default, so the 'behind parked cars' rule
        # and the 'no car in disputed pixels' rule had no car pixels to work with. If your old runs used
        # --negatives sidewalk,curb,grass,car, add that option.
        "v7d_like": {
            "negatives": "sidewalk,curb,grass", "scale": 4, "cam_height": 2.7, "keep_below": 50.0,
            "sandwich_m": 4.0, "sandwich_axes": "along", "cobble_ring": 0.8, "island_share": 0.03,
            "tie_margin": 0.34, "tie_sigma": 6.0, "hole_frac": 0.02, "box_threshold": 0.25, "text_threshold": 0.25,
            "soil_sat": 110, "green_sat": 70, "cobble_max_share": 0.35, "cobble_prompt": "cobblestone",
        },
        # no overrides: use CFG['masks'] as it is now (so a change of CFG['masks'] is really used)
        "current": {},
    },
    # settings of `masks-compare`
    "masks_compare": {
        "shrink": 4,              # pictures are the mask size divided by this
        "truth_white_min": 192,   # hand-painted truth: pixel value at least this = road
        "truth_black_max": 63,    # hand-painted truth: pixel value at most this = not road; in between = not defined
        "jpg_quality": 90,        # quality of the comparison pictures
        "base_grey": 70,          # picture background (0-255) when no panorama is given
        "mix": 0.55,              # weight of the photo / background under the colour
        "worst_n": 5,             # how many panoramas with the largest difference are listed in the summary
    },
}

# --- constants that were magic numbers inside the original functions (values NOT changed) ---
_MSK_RING_PX = 6                  # cobble_inside_road: ring around a patch (mask px) used to look at its surroundings
_MSK_MIN_PATCH_PX = 30            # cobble_inside_road: patches smaller than this (mask px) are ignored
_MSK_MIN_GROUND_PX = 3            # cobble_inside_road: need at least this many ground pixels to measure the width
_MSK_MIN_DEPTH_RAD = 0.01         # cobble_inside_road: pixels less than this (rad) below the horizon have no ground
_MSK_COBBLE_MAX_WIDTH_M = 6.0     # cobble_inside_road: default width limit; the command passes sandwich_m instead
_MSK_SAND_RADIUS_M = 15.0         # sandwiched_by_road: bird-eye map reaches this far from the camera (m)
_MSK_SAND_CELL_M = 0.1            # sandwiched_by_road: size of one bird-eye cell (m)
_MSK_SAND_MIN_DEPTH_DEG = 0.5     # sandwiched_by_road: pixels less than this many degrees below the horizon are skipped
_MSK_ISLAND_BAND_DEG = 12.0       # remove_green_islands: the main road is looked for in this band above keep_below
_MSK_CARS_SIDE_MIN_DEG = 40.0     # beyond_parked_cars: side of the van starts this far from the driving direction
_MSK_CARS_SIDE_MAX_DEG = 140.0    # beyond_parked_cars: side of the van ends here
_MSK_CARS_KEEP_BELOW_DEG = 30.0   # beyond_parked_cars: default depth limit (the command passes keep_below instead)
_MSK_CARS_MIN_PX = 6              # beyond_parked_cars: a column needs at least this many car pixels
_MSK_VOTE_SHARE = 0.5             # a pixel is 'cobblestone' when more than this share of its views said so
_MSK_BLUR_K = 9                   # not_paved_colour: median blur size (px)
_MSK_SOIL_HUE_LO, _MSK_SOIL_HUE_HI = 20, 170     # soil / wood chips: hue <= LO or >= HI (OpenCV hue 0-179)
_MSK_GREEN_HUE_LO, _MSK_GREEN_HUE_HI = 30, 90    # grass / leaves hue range
_MSK_MIN_VALUE = 40               # not_paved_colour: dark pixels (value below this) are never flagged
_MSK_DUMMY_LAT_DEG = -10.0        # --dummy-test detector: 'road' starts this far below the horizon
_MSK_WARN_LOW = 0.20              # summary: warn when the road share of seen ground is below this
_MSK_WARN_HIGH = 0.95             # summary: warn when the road share of seen ground is above this
_MSK_PREVIEW_SHRINK = 2           # preview jpg is the mask size divided by this
_MSK_PREVIEW_QUALITY = 85         # preview jpg quality
_MSK_PREVIEW_MIX = 0.5            # preview: weight of the photo under the green / red tint
_MSK_PREVIEW_TINT = 110           # preview: strength of the tint (BGR channel value added)
_MSK_PREVIEW_LINE_BIG = 3         # preview: outline width of the cobblestone rule
_MSK_PREVIEW_LINE = 2             # preview: outline width of the other rules
_MSK_COL_COBBLE = (0, 255, 255)   # BGR yellow: cobblestone in road
_MSK_COL_TIE = (255, 255, 0)      # cyan: disputed pixels settled
_MSK_COL_SAND = (255, 0, 255)     # magenta: sandwiched by road
_MSK_COL_BEYOND = (255, 120, 0)   # blue: behind parked cars -> red
_MSK_COL_ISLAND = (0, 140, 255)   # orange: green islands -> red
_MSK_ROAD, _MSK_NOT_ROAD, _MSK_UNSEEN = 255, 0, 128     # values in the mask PNG
_MSK_CMP_BLUE = (255, 0, 0)       # masks-compare: road only in A (BGR)
_MSK_CMP_ORANGE = (0, 165, 255)   # masks-compare: road only in B
_MSK_CMP_SAME = (150, 150, 150)   # masks-compare: A and B agree
_MSK_CMP_GREEN = (0, 200, 0)      # masks-compare: road in the A / B panels
_MSK_CMP_RED = (0, 0, 200)        # masks-compare: not road in the A / B panels
_MSK_CMP_TEXT = (255, 255, 255)   # masks-compare: label colour
_MSK_CMP_FONT_SCALE = 0.7         # masks-compare: label size on the pictures (cv2 font scale)
_MSK_CMP_PANO_SHRINK = 8          # masks-compare: panorama is read at 1/8 size, then fitted to the panel
_MSK_VEH_EDIT_GREY = 110          # vehicle-mask-edit: preview background when no <name>_mean.png exists
_MSK_VEH_PREVIEW_MIX = 0.5        # vehicle-mask preview: weight of the red over the median image
_MSK_CMP_ALL = "ALL"              # masks-compare: name of the pooled row in the csv


class _MskDummyDetector:
    """Test hook only (--dummy-test): pretends the right-hand half of the lower panorama is road and the
    left-hand half sidewalk, so the geometry can be checked without any model."""

    def __init__(self):
        self.cur = None

    def detect(self, img, prompts):
        from types import SimpleNamespace
        mx, my = self.cur
        lon = (mx / CFG["pano_w"] - 0.5) * 360.0
        lat = 90.0 - my / CFG["pano_h"] * 180.0
        road = (lon > 0) & (lat < _MSK_DUMMY_LAT_DEG)
        side = (lon < 0) & (lat < _MSK_DUMMY_LAT_DEG)
        return [SimpleNamespace(label="road", score=0.9, bbox=(0, 0, 1, 1), mask=road),
                SimpleNamespace(label="sidewalk", score=0.9, bbox=(0, 0, 1, 1), mask=side)]


def _msk_build_detector(o, dummy):
    """Grounded-SAM of the sibling project (lazy imports: torch etc. are only loaded here)."""
    if dummy:
        return _MskDummyDetector()
    import yaml
    sys.path.insert(0, os.path.abspath(o["package_root"]))
    from pano_assets.detection.grounded_sam import GroundedSAMDetector
    with open(o["config"], encoding="utf-8") as f:
        g = dict(yaml.safe_load(f)["detection"]["grounded_sam"])
    return GroundedSAMDetector(g["gdino_config"], g["gdino_weights"], g["sam_weights"],
                               g.get("sam_type", "vit_h"), o["box_threshold"], o["text_threshold"],
                               g.get("device", "cuda"), True,
                               sam_half=g.get("sam_half", False), sam_device=g.get("sam_device"))


def _msk_classify(label, neg_words):
    lab = label.lower()
    if "road" in lab:          # road first: merged phrases like "road sidewalk" are road
        return "road"
    if any(w in lab for w in neg_words):
        return "neg"
    return None


def _msk_not_paved_colour(img, soil_sat=None, green_sat=None):
    """True where the photo pixel is strongly red-brown (wood chips, soil) or strongly green (grass, leaves):
    those can never be cobblestone / paved. Smoothed so single noisy pixels do not matter."""
    soil_sat = CFG["masks"]["soil_sat"] if soil_sat is None else soil_sat
    green_sat = CFG["masks"]["green_sat"] if green_sat is None else green_sat
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
    soil = ((hh <= _MSK_SOIL_HUE_LO) | (hh >= _MSK_SOIL_HUE_HI)) & (ss >= soil_sat) & (vv >= _MSK_MIN_VALUE)
    green = (hh >= _MSK_GREEN_HUE_LO) & (hh <= _MSK_GREEN_HUE_HI) & (ss >= green_sat) & (vv >= _MSK_MIN_VALUE)
    bad = (soil | green).astype(np.uint8) * 255
    bad = cv2.medianBlur(bad, _MSK_BLUR_K)
    return bad > 0


def _msk_fill_enclosed_holes(road, max_frac):
    """Grounding DINO + SAM outline the road WITHOUT the manhole covers, drains and paint on it (they are
    separate objects), and those holes are often labelled 'curb'. A non-road patch that is completely
    surrounded by road (does not touch the crop border) and is small is part of the road surface: fill it."""
    if max_frac <= 0:
        return road
    h, w = road.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((~road).astype(np.uint8), connectivity=4)
    if n <= 1:
        return road
    x, y, bw, bh, area = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 4]
    inner = (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h) & (area <= max_frac * h * w)
    inner[0] = False  # label 0 is the road itself
    return road | inner[lab]


def _msk_cobble_inside_road(mask, cobble, car, ring_share, keep_below=None, ring_px=_MSK_RING_PX,
                            max_width=_MSK_COBBLE_MAX_WIDTH_M, cam_h=None):
    """version-1 mask (255 road / 0 not / 128 not seen) -> red cobblestone patches surrounded mostly by road
    become road. Cars, 'not seen' and the van area never change. Returns (new mask, changed pixels)."""
    keep_below = CFG["masks"]["keep_below"] if keep_below is None else keep_below
    cam_h = CFG["masks"]["cam_height"] if cam_h is None else cam_h
    MH = mask.shape[0]
    lat = 90.0 - (np.arange(MH) + 0.5) / MH * 180.0
    allowed = np.repeat((lat >= -keep_below)[:, None], mask.shape[1], axis=1)
    cand = (mask == 0) & cobble & ~car & allowed
    changed = np.zeros_like(cand)
    if not cand.any():
        return mask, changed
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area < _MSK_MIN_PATCH_PX:
            continue
        x0, y0 = max(x - ring_px - 1, 0), max(y - ring_px - 1, 0)
        x1, y1 = min(x + bw + ring_px + 1, mask.shape[1]), min(y + bh + ring_px + 1, MH)
        comp = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(comp, k) > 0) & (comp == 0)
        around = mask[y0:y1, x0:x1][ring]
        around = around[around != 128]          # only what was seen
        if len(around) and (around == 255).mean() >= ring_share:
            # NARROW on the ground (a crossing / strip), not a wide square: width across its main axis <= max_width
            yy, xx = np.nonzero(comp)
            la = np.radians(90.0 - (yy + y0 + 0.5) / MH * 180.0)
            lo = ((xx + x0 + 0.5) / mask.shape[1] - 0.5) * 2 * np.pi
            okp = la < -_MSK_MIN_DEPTH_RAD
            if okp.sum() >= _MSK_MIN_GROUND_PX:
                rg = cam_h / np.tan(-la[okp])
                P = np.c_[rg * np.sin(lo[okp]), rg * np.cos(lo[okp])]
                P = P - P.mean(axis=0)
                ev, evec = np.linalg.eigh(np.cov(P.T))
                width = float(np.ptp(P @ evec[:, 0]))       # extent across the main axis
                if width > max_width:
                    continue
            changed[y0:y1, x0:x1] |= comp.astype(bool)
    out = mask.copy()
    out[changed] = 255
    return out, changed


def _msk_sandwiched_by_road(mask, car, max_m=_MSK_COBBLE_MAX_WIDTH_M, keep_below=None, cam_h=None, only=None,
                            radius=_MSK_SAND_RADIUS_M, cell=_MSK_SAND_CELL_M, axes="both"):
    """A red PAVED pixel (only = cobblestone answer; never grass, never a car) is inside the road when, on the
    GROUND seen from above, road lies on BOTH sides of it along a straight line within max_m metres
    (along the street; with axes='both' also across it; not diagonally: a corner of a square next to two roads is
    not a crossing). A crossing is narrow with road on both sides; a square beside the van is wide and has no road
    on its far side, so it stays red. Ground positions from camera geometry only (camera cam_h m above a flat
    road, level camera); no LiDAR. Works within `radius` m of the camera."""
    keep_below = CFG["masks"]["keep_below"] if keep_below is None else keep_below
    cam_h = CFG["masks"]["cam_height"] if cam_h is None else cam_h
    MH, MW = mask.shape
    n = int(radius / cell)
    gx = (np.arange(-n, n + 1) + 0.0) * cell                    # metres, x = right, y = forward
    X, Y = np.meshgrid(gx, gx)
    R = np.hypot(X, Y)
    lon = np.arctan2(X, Y)
    lat = -np.arctan2(cam_h, np.maximum(R, 1e-6))
    px = np.clip(((lon / (2 * np.pi) + 0.5) * MW).astype(np.int64), 0, MW - 1)
    py = np.clip(((0.5 - lat / np.pi) * MH).astype(np.int64), 0, MH - 1)
    ok = (R <= radius) & (np.degrees(lat) >= -keep_below)
    bev = np.where(ok, mask[py, px], 128)                       # top-down map of the version mask (about 301x301 cells: small)
    road = bev == 255
    k = min(int(round(max_m / cell)), road.shape[0] - 1)       # a longer reach than the map cannot see more (and would crash)

    def near_road(dy, dx):
        hit = np.zeros(road.shape, bool)
        for s in range(1, k + 1):
            sh = np.zeros_like(road)
            ys, xs = dy * s, dx * s
            src = road[max(ys, 0):road.shape[0] + min(ys, 0), max(xs, 0):road.shape[1] + min(xs, 0)]
            sh[max(-ys, 0):road.shape[0] + min(-ys, 0), max(-xs, 0):road.shape[1] + min(-xs, 0)] = src
            hit |= sh
        return hit

    sand = np.zeros(road.shape, bool)
    for dy, dx in (((1, 0),) if axes == "along" else ((0, 1), (1, 0))):        # across and along the street (the van drives along the street)
        sand |= near_road(dy, dx) & near_road(-dy, -dx)
    # back to the panorama: every candidate pixel looks up its ground cell
    lat_p = 90.0 - (np.arange(MH) + 0.5) / MH * 180.0
    lon_p = ((np.arange(MW) + 0.5) / MW - 0.5) * 2 * np.pi
    red = (mask == 0) & ~car & ((lat_p < -_MSK_SAND_MIN_DEPTH_DEG) & (lat_p >= -keep_below))[:, None]
    if only is not None:
        red &= only
    ys, xs = np.nonzero(red)
    changed = np.zeros(mask.shape, bool)
    if len(ys):
        rg = cam_h / np.tan(np.radians(-lat_p[ys]))
        cx = np.round(rg * np.sin(lon_p[xs]) / cell).astype(np.int64) + n
        cy = np.round(rg * np.cos(lon_p[xs]) / cell).astype(np.int64) + n
        inb = (rg <= radius) & (cx >= 0) & (cx <= 2 * n) & (cy >= 0) & (cy <= 2 * n)
        hit = np.zeros(len(ys), bool)
        hit[inb] = sand[cy[inb], cx[inb]]
        changed[ys[hit], xs[hit]] = True
    out = mask.copy()
    out[changed] = 255
    return out, changed


def _msk_remove_green_islands(mask, keep_below=None, max_share=None):
    """green areas NOT connected to the main road (the large green area around the van) are mistakes inside a
    square, island or sidewalk: they become red. Connection also across the left/right seam of the panorama.
    Only islands smaller than max_share of the seen ground are removed (a big separate road stays)."""
    from scipy import ndimage
    keep_below = CFG["masks"]["keep_below"] if keep_below is None else keep_below
    max_share = CFG["masks"]["island_share"] if max_share is None else max_share
    MH, MW = mask.shape
    road = mask == 255
    lab, n = ndimage.label(road, structure=np.ones((3, 3)))
    if n <= 1:
        return mask, np.zeros(mask.shape, bool)
    parent = np.arange(n + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for r in np.flatnonzero(road[:, 0] & road[:, -1]):      # the panorama wraps around left / right
        a_, b_ = find(lab[r, 0]), find(lab[r, -1])
        parent[a_] = b_
    roots = np.array([find(i) for i in range(n + 1)])
    lab = roots[lab]
    lat = 90.0 - (np.arange(MH) + 0.5) / MH * 180.0
    band = (lat <= -(keep_below - _MSK_ISLAND_BAND_DEG)) & (lat >= -keep_below)    # the road right around the van
    main_ids = set(np.unique(lab[band][road[band]]).tolist()) - {0}
    if not main_ids:                                             # fall back: the biggest green area
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        main_ids = {int(sizes.argmax())}
    seen = (mask != 128).sum()
    sizes = np.bincount(lab.ravel(), minlength=lab.max() + 1)
    small = np.zeros(lab.max() + 1, bool)
    small[1:] = sizes[1:] < max_share * max(seen, 1)
    for i in main_ids:
        small[i] = False
    changed = small[lab] & road
    out = mask.copy()
    out[changed] = 0
    return out, changed


def _msk_beyond_parked_cars(mask, car, side_min=_MSK_CARS_SIDE_MIN_DEG, side_max=_MSK_CARS_SIDE_MAX_DEG,
                            keep_below=_MSK_CARS_KEEP_BELOW_DEG, min_car_px=_MSK_CARS_MIN_PX):
    """to the SIDE of the van, ground beyond a parked car (between the car and the horizon) is not road:
    it is the sidewalk behind the parking lane, mostly hidden by the car. Returns (new mask, changed)."""
    MH, MW = mask.shape
    lon = ((np.arange(MW) + 0.5) / MW - 0.5) * 360.0          # 0 = driving direction
    side = (np.abs(lon) >= side_min) & (np.abs(lon) <= side_max)
    lat = 90.0 - (np.arange(MH) + 0.5) / MH * 180.0
    ground = (lat < 0) & (lat >= -keep_below)
    changed = np.zeros(mask.shape, bool)
    for c in np.flatnonzero(side):
        col = car[:, c] & ground
        if col.sum() < min_car_px:
            continue
        rb = int(np.flatnonzero(col).max())                    # where the car meets the ground on our side
        sel = (np.arange(MH) < rb) & ground & (mask[:, c] == 255)
        changed[sel, c] = True
    out = mask.copy()
    out[changed] = 0
    return out, changed


# ---- options: preset fills the defaults, the command line overrides them for one run ----------------------
_MSK_OPT_KEYS = ("negatives", "scale", "cam_height", "keep_below", "sandwich_m", "sandwich_axes",
                 "cobble_ring", "island_share", "tie_margin", "tie_sigma", "hole_frac",
                 "box_threshold", "text_threshold", "soil_sat", "green_sat", "cobble_max_share",
                 "package_root", "config", "cobble_prompt", "vehicle_mask")


def _msk_opts(a):
    """Final settings of one run: CFG['masks'] -> preset on top -> command line on top.
    Also returns which keys the preset and the command line changed (for the log and masks_settings.json)."""
    c = CFG["masks"]
    presets = CFG["masks_presets"]
    name = getattr(a, "preset", None) or c.get("preset", "current")
    if name not in presets:
        sys.exit(f"unknown --preset '{name}'. Known presets: {', '.join(sorted(presets))}")
    base = {k: c.get(k) for k in _MSK_OPT_KEYS}
    base.update(presets[name])                    # the preset's values replace the CFG values
    o = dict(base)
    cli = []
    for k in _MSK_OPT_KEYS:
        v = getattr(a, k, None)
        if v is not None:
            if v != o[k]:
                cli.append(k)
            o[k] = v
    o["beyond_cars"] = not a.no_beyond_cars
    o["colour_guard"] = not a.no_colour_guard
    o["dummy"] = bool(a.dummy_test)
    o["preset"] = name
    o["preset_changes"] = sorted(k for k in presets[name] if presets[name][k] != c.get(k))
    o["cli_changes"] = cli + (["no_beyond_cars"] if a.no_beyond_cars else []) + \
        (["no_colour_guard"] if a.no_colour_guard else [])
    return o


def _msk_settings_dict(o):
    """what is written to masks_settings.json (everything that decides how the masks look)."""
    keep = [k for k in _MSK_OPT_KEYS if k not in ("package_root", "config")] + ["beyond_cars", "colour_guard"]
    return {"preset": o["preset"], "settings": {k: o[k] for k in keep},
            "changed_by_preset_vs_CFG": o["preset_changes"], "changed_on_command_line": o["cli_changes"],
            "pano_w": CFG["pano_w"], "pano_h": CFG["pano_h"]}


def _msk_settings_text(o):
    d = _msk_settings_dict(o)
    lines = [f"preset: {d['preset']}  (differs from CFG['masks'] in: {', '.join(d['changed_by_preset_vs_CFG']) or 'nothing'})",
             f"command line changed: {', '.join(d['changed_on_command_line']) or 'nothing'}",
             "final settings: " + ", ".join(f"{k}={v}" for k, v in d["settings"].items())]
    if o["vehicle_mask"]:
        lines.append(f"vehicle mask: {o['vehicle_mask']} (these pixels are forced to not-road)")
    if o["sandwich_m"] <= 0:
        lines.append("[note] sandwich_m <= 0 switches the sandwich rule AND the cobble ring rule off "
                     "(the ring rule uses sandwich_m as its width limit, as in the old script)")
    return "\n".join(lines)


def _msk_score_crop(det, img, prompts, neg_words, dbg, path):
    """one crop: best score per pixel among road outlines / non-road outlines / car outlines / grass outlines."""
    h, w = img.shape[:2]
    road_s = np.zeros((h, w), np.float32)
    neg_s = np.zeros((h, w), np.float32)
    car_s = np.zeros((h, w), np.float32)
    grass_s = np.zeros((h, w), np.float32)
    n_road = n_neg = 0
    for d in det.detect(img, prompts):
        m = getattr(d, "mask", None)
        kind = _msk_classify(str(d.label), neg_words)
        if dbg is not None:
            dbg.writerow([os.path.basename(path), d.label, f"{float(d.score):.3f}", kind or "",
                          f"{(m.mean() if m is not None else 0):.3f}"])
        if m is None or kind is None:
            continue
        if kind == "road":
            np.maximum(road_s, np.where(m, float(d.score), 0.0), out=road_s)
            n_road += 1
        else:
            np.maximum(neg_s, np.where(m, float(d.score), 0.0), out=neg_s)
            if "car" in str(d.label).lower():          # remembered only, not used in the decision
                np.maximum(car_s, np.where(m, float(d.score), 0.0), out=car_s)
            if "grass" in str(d.label).lower():        # remembered only: grass is never cobblestone
                np.maximum(grass_s, np.where(m, float(d.score), 0.0), out=grass_s)
            n_neg += 1
    return road_s, neg_s, car_s, grass_s, n_road, n_neg


def _msk_finish(road_v, neg_v, car_v, cob_v, MH, MW, o):
    """votes (flat arrays, one value per mask pixel) -> final mask + the pixels each rule changed.
    Order of the rules is the original one: tie -> green islands -> beyond cars -> sandwich -> cobble ring."""
    seen = road_v + neg_v
    out = np.full(MH * MW, 128, np.uint8)
    out[seen > 0] = 0
    out[(seen > 0) & (road_v >= neg_v)] = 255
    out = out.reshape(MH, MW)
    v1 = out.copy()
    # DISPUTED pixels only (the hatched red/green where the views disagree): neighbourhood majority.
    # Where the views clearly agree, the pixel stays exactly as version 1.
    tie_changed = np.zeros(out.shape, bool)
    if o["tie_margin"] > 0:
        rv, nv = road_v.reshape(MH, MW), neg_v.reshape(MH, MW)
        sv = rv + nv
        marg = np.where(sv > 0, (rv - nv) / np.maximum(sv, 1e-9), 1.0)
        lat_ = 90.0 - (np.arange(MH) + 0.5) / MH * 180.0
        tie = (sv > 0) & (np.abs(marg) < o["tie_margin"]) & (lat_ >= -o["keep_below"])[:, None] & \
            ~(car_v.reshape(MH, MW) > 0)
        rs = cv2.GaussianBlur(rv, (0, 0), o["tie_sigma"])
        ns = cv2.GaussianBlur(nv, (0, 0), o["tie_sigma"])
        newv = np.where(rs >= ns, 255, 0).astype(np.uint8)
        tie_changed = tie & (newv != out)
        out[tie] = newv[tie]
    islands = np.zeros(out.shape, bool)
    if o["island_share"] > 0:
        out, islands = _msk_remove_green_islands(out, o["keep_below"], o["island_share"])
    beyond = np.zeros(out.shape, bool)
    car_b = (car_v > 0).reshape(MH, MW)
    if o["beyond_cars"]:
        out, beyond = _msk_beyond_parked_cars(out, car_b, keep_below=o["keep_below"])
    cob_mask = (cob_v > _MSK_VOTE_SHARE * np.maximum(seen, 1e-9)).reshape(MH, MW)
    sand = np.zeros(out.shape, bool)
    if o["sandwich_m"] > 0:
        out, sand = _msk_sandwiched_by_road(out, car_b, o["sandwich_m"], o["keep_below"], o["cam_height"],
                                            only=cob_mask, axes=o["sandwich_axes"])
    # NOTE: max_width = sandwich_m, so sandwich_m = 0 (off) also switches the cobble ring rule off (see BUGS FOUND)
    out, changed = _msk_cobble_inside_road(out, cob_mask, car_b, o["cobble_ring"], o["keep_below"],
                                           max_width=o["sandwich_m"], cam_h=o["cam_height"])
    return out, dict(v1=v1, tie=tie_changed, islands=islands, beyond=beyond, sand=sand, cobble=changed)


def _msk_write_preview(path, pano_path, out, ch, show_changes):
    MH, MW = out.shape
    pim = imread_u(pano_path, REDUCED[4]) if os.path.exists(pano_path) else None
    if pim is None:
        return False
    pim = cv2.resize(pim, (MW, MH))
    tint = pim.copy()
    tint[out == 255] = (_MSK_PREVIEW_MIX * tint[out == 255] + (0, _MSK_PREVIEW_TINT, 0)).astype(np.uint8)
    tint[out == 0] = (_MSK_PREVIEW_MIX * tint[out == 0] + (0, 0, _MSK_PREVIEW_TINT)).astype(np.uint8)
    if show_changes:
        cnts, _ = cv2.findContours(ch["cobble"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(tint, cnts, -1, _MSK_COL_COBBLE, _MSK_PREVIEW_LINE_BIG)
        for chm, col in ((ch["tie"], _MSK_COL_TIE), (ch["sand"], _MSK_COL_SAND),
                         (ch["beyond"], _MSK_COL_BEYOND), (ch["islands"], _MSK_COL_ISLAND)):
            cnts, _ = cv2.findContours(chm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(tint, cnts, -1, col, _MSK_PREVIEW_LINE)
    return imwrite_u(path, cv2.resize(tint, (MW // _MSK_PREVIEW_SHRINK, MH // _MSK_PREVIEW_SHRINK)),
                     [cv2.IMWRITE_JPEG_QUALITY, _MSK_PREVIEW_QUALITY])


def _msk_check_crops(groups, panos, pano_dir):
    """crops must exist for every panorama and every panorama must have all views (CFG cut: yaws x pitches).
    Returns a list of warning lines (also printed)."""
    cut = CFG["cut"]
    yaws = [float(v) for v in cut["yaws"].split(",") if v.strip()]
    pitches = [float(v) for v in cut["pitches"].split(",") if v.strip()]
    want = {(y % 360.0, p) for y in yaws for p in pitches}
    warns = []
    short = 0
    for pano in panos:
        have = {(y % 360.0, p) for _, y, p, _ in groups[pano]}
        miss = sorted(want - have)
        if miss:
            short += 1
            warns.append(f"{pano}: {len(have)} of {len(want)} views found, missing (yaw, pitch): "
                         + ", ".join(f"({y:g},{p:g})" for y, p in miss))
    if pano_dir:
        names = [pano_stem(f) for f in sorted(glob.glob(os.path.join(glob.escape(pano_dir), "*.jpg")))]
        nocrop = [n for n in names if n not in groups]
        for n in nocrop:
            warns.append(f"{n}: panorama has NO crops in --crops-dir (no mask will be made)")
        log(f"check: {len(names)} panoramas in --pano-dir, {len(nocrop)} without crops")
    else:
        log("check: --pano-dir not given, cannot check for panoramas without crops")
    log(f"check: {len(panos)} panoramas with crops, expected {len(want)} views each "
        f"({len(yaws)} yaws x {len(pitches)} pitches), {short} panoramas with missing views")
    for w in warns:
        log("  [warn] " + w)
    return warns


def cmd_masks(a):
    """Road mask per panorama.
    Reads : the perspective crops of `cut` (<pano>__yaw..._pitch..._fov70.jpg) in --crops-dir; Grounded-SAM of the sibling project
            (--package-root folder + --config yaml with the weights). --pano-dir only for the previews.
    Writes: <out-dir>/<pano>_road.png (255 road, 0 not road, 128 not seen by any view; size = panorama / scale),
            optional <pano>_road_preview.jpg (green = road, red = not road), masks_summary.txt (road share per run,
            warning list), optional --debug-csv (one row per Grounded-SAM outline).
            masks_settings.json (preset name + every final setting of this run, so the run can be repeated).
    Vehicle: --vehicle-mask <png> (white = camera / van; see `vehicle-mask`) forces those pixels to 0 after the normal mask is built;
            the number of forced pixels (and how many of them were road) is in the log and in masks_summary.txt.
    Presets: --preset current (default, CFG['masks']) or --preset v7d_like (defaults of the old make_road_masks7.py);
            options on the command line override the preset. Compare two runs with `masks-compare`.
    Example: python damage_pipeline.py masks --crops-dir D:\\data\\crops --out-dir D:\\runs\\road_masks --package-root C:\\gh\\previous_tests_vittorio --config C:\\gh\\previous_tests_vittorio\\config\\default.yaml --pano-dir D:\\panos --preset current --preview 10 --limit-panos 3
    """
    o = _msk_opts(a)
    if not o["dummy"] and (not o["package_root"] or not o["config"]):
        sys.exit("--package-root and --config are required (or set CFG['masks']['package_root'] / ['config'])")
    neg_words = [w.strip().lower() for w in o["negatives"].split(",") if w.strip()]
    prompts = ["road"] + neg_words
    PW, PH = CFG["pano_w"], CFG["pano_h"]
    scale = o["scale"]
    if scale < 1 or PW % scale or PH % scale:       # otherwise the mask columns do not fit the panorama
        sys.exit(f"--scale {scale} must divide the panorama size {PW}x{PH} exactly (try 1, 2, 4, 8)")
    log(_msk_settings_text(o))
    # vehicle mask: loaded once, resized to the mask size, applied to every panorama below
    veh = None
    veh_resized = False
    if o["vehicle_mask"]:
        veh, veh_resized = _msk_load_vehicle(o["vehicle_mask"], PH // scale, PW // scale)
        log(f"vehicle mask: {int(veh.sum())} pixels ({100.0 * veh.mean():.2f}% of the mask)"
            + (", resized with nearest neighbour to the mask size" if veh_resized else ""))

    groups = defaultdict(list)
    skipped_names = 0
    for p in sorted(glob.glob(os.path.join(glob.escape(a.crops_dir), "*.jpg"))):
        t = parse_tag(pano_stem(p))
        if t:
            groups[t[0]].append((p, t[1], t[2], t[3]))
        else:
            skipped_names += 1
    if skipped_names:
        log(f"  [warn] {skipped_names} .jpg files in --crops-dir have no '__yaw.._pitch.._fov..' tag and are ignored")
    panos = sorted(groups)
    if not panos:
        sys.exit("no tagged crops found in --crops-dir")
    warns = _msk_check_crops(groups, panos if not a.limit_panos else panos[: a.limit_panos], a.pano_dir)
    if a.limit_panos:
        panos = panos[: a.limit_panos]
    ensure_dir(a.out_dir)
    with open(os.path.join(a.out_dir, "masks_settings.json"), "w", encoding="utf-8") as fj:
        json.dump(_msk_settings_dict(o), fj, indent=2)

    det = _msk_build_detector(o, o["dummy"])
    dbg = dbg_f = None
    if a.debug_csv:
        dbg_f = open(a.debug_csv, "w", newline="", encoding="utf-8")
        dbg = csv.writer(dbg_f)
        dbg.writerow(["crop", "label", "score", "kind", "crop_share"])
    MW, MH = PW // scale, PH // scale
    maps = {}
    t0 = time.time()
    stats = []                      # (pano, road share of seen ground or None)
    unreadable = []
    write_failed = []
    veh_forced = veh_was_road = 0   # vehicle pixels forced to 0, and how many of them were road
    try:
        for n, pano in enumerate(panos, 1):
            guard_removed = guard_total = 0
            road_v = np.zeros(MH * MW, np.float64)
            neg_v = np.zeros(MH * MW, np.float64)
            car_v = np.zeros(MH * MW, np.float64)
            cob_v = np.zeros(MH * MW, np.float64)
            n_road = n_neg = 0
            for path, yaw, pitch, fov in groups[pano]:
                img = imread_u(path)               # imread_u: also works with accents in the path
                if img is None:
                    log(f"  [skip] unreadable {path}")
                    unreadable.append(path)
                    continue
                h, w = img.shape[:2]
                key = (w, h, yaw, pitch, fov)
                if key not in maps:
                    mx, my = build_remap(PW, PH, w, h, fov, yaw, pitch)
                    ix = (mx // scale).astype(np.int64) % MW                  # % MW: wraps at the left/right seam
                    iy = np.clip((my // scale).astype(np.int64), 0, MH - 1)   # clip: last row is exactly PH
                    maps[key] = (mx, my, (iy * MW + ix).ravel())
                mx, my, idx = maps[key]
                if o["dummy"]:
                    det.cur = (mx, my)
                road_s, neg_s, car_s, grass_s, nr, nn = _msk_score_crop(det, img, prompts, neg_words, dbg, path)
                n_road += nr
                n_neg += nn
                road = (road_s > 0) & (road_s >= neg_s)
                road = _msk_fill_enclosed_holes(road, o["hole_frac"])
                neg = (neg_s > 0) & ~road
                road_v += np.bincount(idx, weights=road.ravel(), minlength=MH * MW)
                neg_v += np.bincount(idx, weights=(neg & ~road).ravel(), minlength=MH * MW)
                # --- version 5 only: a SEPARATE question for cobblestone (does not change the answers above)
                cob = np.zeros((h, w), bool)
                for d in det.detect(img, [o["cobble_prompt"]]):
                    m = getattr(d, "mask", None)
                    if m is not None and o["cobble_prompt"].split()[0].lower() in str(d.label).lower():
                        if float(m.mean()) > o["cobble_max_share"]:   # grabbed something big (e.g. a grass island)
                            continue
                        cob |= m.astype(bool)
                cob &= ~(grass_s > 0)                              # where version 1 saw grass, it is not cobblestone
                if o["colour_guard"]:                              # version 6: red-brown (mulch / soil) or green is not paved
                    bad = _msk_not_paved_colour(img, o["soil_sat"], o["green_sat"])
                    guard_total += int(cob.sum())
                    guard_removed += int((cob & bad).sum())
                    cob &= ~bad
                car_v += np.bincount(idx, weights=(car_s > 0).ravel(), minlength=MH * MW)
                cob_v += np.bincount(idx, weights=cob.ravel(), minlength=MH * MW)
            out, ch = _msk_finish(road_v, neg_v, car_v, cob_v, MH, MW, o)
            v_n = v_road = 0
            if veh is not None:
                # the van is never ground: 0 = not road (also where no view saw it)
                v_n, v_road = int(veh.sum()), int((out[veh] == 255).sum())
                out[veh] = 0
                veh_forced += v_n
                veh_was_road += v_road
                log(f"  {pano}: vehicle pixels forced to not-road: {v_n}, of which were road: {v_road}")
            if not imwrite_u(os.path.join(a.out_dir, f"{pano}_road.png"), out):
                log(f"  [error] cannot write the mask of {pano}")
                write_failed.append(pano)
            n_seen = int((out != 128).sum())
            share = (out == 255).sum() / n_seen if n_seen else None
            stats.append((pano, share))

            if a.preview and n <= a.preview and a.pano_dir:
                ok = _msk_write_preview(os.path.join(a.out_dir, f"{pano}_road_preview.jpg"),
                                        os.path.join(a.pano_dir, pano + ".jpg"), out, ch, a.show_changes)
                if not ok:
                    log(f"  [warn] no preview for {pano}: panorama .jpg not found / unreadable in --pano-dir")
            el = time.time() - t0
            log(f"[{n}/{len(panos)}] {pano}: road boxes {n_road}, non-road boxes {n_neg}, "
                f"cobblestone-in-road made road: {100 * ch['cobble'].sum() / max(1, (ch['v1'] != 128).sum()):.2f}% of seen ground, "
                f"colour guard removed {100 * guard_removed / max(1, guard_total):.0f}% of the cobblestone answer, "
                f"road share of seen ground {100 * (share or 0):.0f}% "
                f"({el / n:.1f}s/pano, ~{(len(panos) - n) * el / n / 60:.0f} min left)")
    finally:
        if dbg_f is not None:
            dbg_f.close()

    # ---- summary ----
    shares = [s for _, s in stats if s is not None]
    mean_share = float(np.mean(shares)) if shares else float("nan")
    odd = [(p, s) for p, s in stats if s is None or s < _MSK_WARN_LOW or s > _MSK_WARN_HIGH]
    lines = [f"masks summary: {len(stats)} panoramas, mask size {MW}x{MH} (panorama {PW}x{PH} / {scale}), preset {o['preset']}",
             f"mean road share of seen ground: {100 * mean_share:.1f}%",
             f"panoramas with road share < {100 * _MSK_WARN_LOW:.0f}% or > {100 * _MSK_WARN_HIGH:.0f}%: {len(odd)}"]
    for p, s in odd:
        lines.append(f"  [warn] {p}: " + ("no ground seen at all" if s is None else f"road share {100 * s:.0f}%"))
    if veh is not None:
        lines.append(f"vehicle mask: {o['vehicle_mask']} ({int(veh.sum())} px per mask, "
                     f"resized to the mask size: {'yes' if veh_resized else 'no'})")
        lines.append(f"vehicle pixels forced to not-road: {veh_forced}, of which were road: {veh_was_road}")
    lines.append(f"missing crops / views: {len(warns)}")
    for w in warns:
        lines.append("  [warn] " + w)
    lines.append(f"masks that could not be written: {len(write_failed)}")
    for p in write_failed:
        lines.append("  [error] not written: " + p)
    lines.append(f"unreadable crops skipped: {len(unreadable)}")
    for p in unreadable:
        lines.append("  [warn] unreadable " + p)
    text = "\n".join(lines)
    log("")
    log(text)
    with open(os.path.join(a.out_dir, "masks_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    if veh is not None:
        log(f"vehicle pixels forced to not-road: {veh_forced}, of which were road: {veh_was_road}")
    log(f"\nDone: {len(stats) - len(write_failed)} masks in {a.out_dir}  (255 road, 0 not road, 128 not seen)")
    if write_failed:
        log(f"[FAILED] {len(write_failed)} masks could not be written")
        return 1
    return 0


def register_masks(sub):
    p = sub.add_parser("masks", help="one road mask per panorama (Grounded-SAM, needs the sibling project)")
    p.add_argument("--crops-dir", required=True, help="the crops made by `cut`")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--preset", default=None,
                   help="named set of defaults: 'current' (CFG masks, default) or 'v7d_like' (defaults of the old "
                        "make_road_masks7.py). Other options override it.")
    p.add_argument("--package-root", default=None, help="previous_tests_vittorio folder (default CFG masks.package_root)")
    p.add_argument("--config", default=None, help="the sibling project's default.yaml (weights)")
    p.add_argument("--negatives", default=None, help="comma list of non-road prompts (default CFG masks.negatives)")
    p.add_argument("--box-threshold", type=float, default=None)
    p.add_argument("--text-threshold", type=float, default=None)
    p.add_argument("--scale", type=int, default=None, help="mask = panorama / scale (4 -> 3072x1536)")
    p.add_argument("--pano-dir", default=None, help="panoramas, used for --preview and to check for missing crops")
    p.add_argument("--preview", type=int, default=0, help="write a preview for the first N panoramas")
    p.add_argument("--limit-panos", type=int, default=0, help="only the first N panoramas (pilot)")
    p.add_argument("--hole-frac", type=float, default=None,
                   help="fill non-road holes enclosed by road up to this share of the crop (manhole covers, drains, paint). 0 = off")
    p.add_argument("--debug-csv", default=None, help="one row per outline: crop, label, score, road/neg, share of crop covered")
    p.add_argument("--cobble-prompt", default=None)
    p.add_argument("--show-changes", action="store_true",
                   help="outline the changes in the previews (yellow / cyan / magenta / blue / orange)")
    p.add_argument("--tie-margin", type=float, default=None,
                   help="pixels where the split views disagree (closer than this share) take the majority of their neighbourhood. 0 = off")
    p.add_argument("--tie-sigma", type=float, default=None, help="neighbourhood size for disputed pixels (mask px)")
    p.add_argument("--island-share", type=float, default=None,
                   help="green areas not connected to the main road and smaller than this share of the seen ground become red. 0 = off")
    p.add_argument("--sandwich-axes", choices=["along", "both"], default=None,
                   help="'along' = road must lie ahead AND behind (a strip crossing the street); 'both' = v6")
    p.add_argument("--sandwich-m", type=float, default=None,
                   help="a red paved pixel with road on both sides within this many metres is inside the road. 0 = off")
    p.add_argument("--cam-height", type=float, default=None, help="camera height above the road, m")
    p.add_argument("--no-beyond-cars", action="store_true",
                   help="switch off: to the side of the van, ground beyond a parked car is not road")
    p.add_argument("--cobble-max-share", type=float, default=None,
                   help="ignore a cobblestone outline covering more than this share of a split view")
    p.add_argument("--cobble-ring", type=float, default=None,
                   help="a cobblestone patch becomes road when at least this share of its surroundings is road (1.01 = off)")
    p.add_argument("--keep-below", type=float, default=None,
                   help="never change more than this many degrees below the horizon (the strip under the van)")
    p.add_argument("--soil-sat", type=int, default=None, help="red-brown pixels with saturation (0-255) at least this are never cobblestone")
    p.add_argument("--green-sat", type=int, default=None, help="green pixels with saturation (0-255) at least this are never cobblestone")
    p.add_argument("--no-colour-guard", action="store_true", help="switch the colour guard off (= version 5)")
    p.add_argument("--vehicle-mask", default=None,
                   help="png of the camera / van (white = van, any size, made by `vehicle-mask` or painted). "
                        "These pixels become 0 (not road) in every mask. Default CFG masks.vehicle_mask")
    p.add_argument("--dummy-test", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_masks)


# =====================================================================================================
# `masks-compare`: two folders of masks side by side (and, optionally, against hand-painted masks)
# =====================================================================================================
def _msk_list_masks(folder):
    """{panorama name: path} of every <pano>_road.png in a folder."""
    out = {}
    for f in sorted(glob.glob(os.path.join(glob.escape(folder), "*_road.png"))):
        out[os.path.basename(f)[: -len("_road.png")]] = f
    return out


def _msk_to_size(img, h, w):
    """nearest-neighbour resize to height h, width w (values 0 / 128 / 255 must never be mixed)."""
    if img.shape[:2] == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)


def _msk_pair_counts(a, b, truth=None):
    """Pixel counts for one panorama. a, b: uint8 masks of the same size (255 road / 0 not road / 128 not seen).
    truth: optional uint8 picture of the same size (white = road, black = not road, grey = not defined).
    Only pixels seen in BOTH masks are compared; pixels that are 128 in either mask are counted separately."""
    cc = CFG["masks_compare"]
    seen = (a != _MSK_UNSEEN) & (b != _MSK_UNSEEN)
    ra, rb = a == _MSK_ROAD, b == _MSK_ROAD
    c = {"pixels": int(a.size), "both_seen": int(seen.sum()),
         "road_a": int((seen & ra).sum()), "road_b": int((seen & rb).sum()),
         "road_a_only": int((seen & ra & ~rb).sum()), "road_b_only": int((seen & rb & ~ra).sum())}
    if truth is not None:
        t_road = truth >= cc["truth_white_min"]
        t_defined = t_road | (truth <= cc["truth_black_max"])
        ev = seen & t_defined                      # judged: truth defined AND both masks saw it
        c["truth_px"] = int(ev.sum())
        c["truth_unseen"] = int((t_defined & ~seen).sum())
        for key, r in (("a", ra), ("b", rb)):
            c[key + "_tp"] = int((ev & r & t_road).sum())
            c[key + "_fp"] = int((ev & r & ~t_road).sum())
            c[key + "_fn"] = int((ev & ~r & t_road).sum())
    return c


def _msk_ratio(n, d, scale=1.0):
    """n / d (times scale) rounded for the csv; empty text when d is 0 (nothing to measure)."""
    return "" if not d else round(scale * n / d, 3)


def _msk_count_row(c):
    """counts -> the numbers of one csv row."""
    r = dict(c)
    r["unseen_either"] = c["pixels"] - c["both_seen"]
    r["unseen_either_pct"] = _msk_ratio(r["unseen_either"], c["pixels"], 100)
    r["differ"] = c["road_a_only"] + c["road_b_only"]
    r["differ_pct"] = _msk_ratio(r["differ"], c["both_seen"], 100)
    r["road_share_a"] = _msk_ratio(c["road_a"], c["both_seen"], 100)
    r["road_share_b"] = _msk_ratio(c["road_b"], c["both_seen"], 100)
    if "truth_px" in c:
        for k in ("a", "b"):
            tp, fp, fn = c[k + "_tp"], c[k + "_fp"], c[k + "_fn"]
            r[k + "_precision"] = _msk_ratio(tp, tp + fp)
            r[k + "_recall"] = _msk_ratio(tp, tp + fn)
            r[k + "_iou"] = _msk_ratio(tp, tp + fp + fn)
    return r


def _msk_paint(base, sel, colour, mix):
    """colour the pixels `sel` of a picture (a mix of the photo and the colour)."""
    base[sel] = (mix * base[sel] + (1 - mix) * np.array(colour, np.float32)).astype(np.uint8)


def _msk_compare_picture(a, b, photo):
    """one picture: A overlay | B overlay | difference (blue = road only in A, orange = road only in B).
    photo = BGR panorama (any size) or None. Size = mask size / CFG shrink."""
    cc = CFG["masks_compare"]
    h, w = max(1, a.shape[0] // cc["shrink"]), max(1, a.shape[1] // cc["shrink"])
    if photo is None:
        base = np.full((h, w, 3), cc["base_grey"], np.uint8)
    else:
        base = cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA)
    a_s, b_s = _msk_to_size(a, h, w), _msk_to_size(b, h, w)
    mix = cc["mix"]

    def overlay(m):
        img = base.copy()
        _msk_paint(img, m == _MSK_ROAD, _MSK_CMP_GREEN, mix)
        _msk_paint(img, m == _MSK_NOT_ROAD, _MSK_CMP_RED, mix)
        return img
    pa, pb = overlay(a_s), overlay(b_s)
    seen = (a_s != _MSK_UNSEEN) & (b_s != _MSK_UNSEEN)
    ra, rb = a_s == _MSK_ROAD, b_s == _MSK_ROAD
    diff = base.copy()
    _msk_paint(diff, seen & (ra == rb), _MSK_CMP_SAME, mix)
    _msk_paint(diff, seen & ra & ~rb, _MSK_CMP_BLUE, 0.0)
    _msk_paint(diff, seen & rb & ~ra, _MSK_CMP_ORANGE, 0.0)
    for img, text in ((pa, "A"), (pb, "B"), (diff, "A only = blue, B only = orange")):
        y = int(30 * _MSK_CMP_FONT_SCALE) + 4
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, _MSK_CMP_FONT_SCALE, (0, 0, 0), 3)
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, _MSK_CMP_FONT_SCALE, _MSK_CMP_TEXT, 1)
    return np.hstack([pa, pb, diff])


def _msk_read_settings(folder):
    """masks_settings.json written by `masks` in that folder, or None."""
    try:
        with open(os.path.join(folder, "masks_settings.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def cmd_masks_compare(a):
    """Compare two folders of road masks (for example two runs of `masks` with different presets).
    Reads : --a and --b, folders with <pano>_road.png (255 road, 0 not road, 128 not seen). Only panoramas present in
            both are compared. If B has another size than A, B is resized to A (nearest neighbour) and this is counted.
            Optional --pano-dir (the panoramas, for pictures on the photo) and --truth (hand-painted masks).
    Writes: <out-dir>/masks_compare.csv (one row per panorama + an ALL row), masks_compare_summary.txt,
            <pano>_compare.jpg (A overlay | B overlay | difference; blue = road only in A, orange = road only in B).
            Default out-dir: a folder 'masks_compare' next to folder A.
    Columns: differ_pct = share of pixels (seen in both) where one says road and the other not road;
            unseen_either = pixels that are 128 in A or in B (not compared); road_share_a / _b = road share of the pixels
            seen in both; road_a_only / road_b_only = pixels that are road in one mask only.
    --truth : to choose the best variant WITH NUMBERS, paint a few masks by hand. Open the panorama (or the preview)
            in any image editor, paint the road WHITE and everything that is not road BLACK, leave what you do not know
            GREY (128), save as <pano>_road.png in one folder. The picture may have any size (it is resized to the mask with
            nearest neighbour; paint without soft edges). Then precision / recall / IoU of the ROAD class are added for A and
            for B, on the pixels where the truth is defined (white or black) and both masks saw the ground.
            Precision = of the pixels called road, how many are road. Recall = of the road pixels, how many were found.
            IoU = overlap / union. Higher is better; a few well-painted panoramas of different places are enough.
    Example: python damage_pipeline.py masks-compare --a D:\\runs\\masks_v7d --b D:\\runs\\masks_current --pano-dir D:\\panos --truth D:\\truth --out-dir D:\\runs\\compare
    """
    cc = CFG["masks_compare"]
    A, B = _msk_list_masks(a.a), _msk_list_masks(a.b)
    T = _msk_list_masks(a.truth) if a.truth else {}
    if not A or not B:
        sys.exit(f"no *_road.png masks found in {'--a' if not A else '--b'} folder")
    both = sorted(set(A) & set(B))
    if not both:
        sys.exit("no panorama has a mask in both folders (names must be <pano>_road.png)")
    out_dir = ensure_dir(a.out_dir or os.path.join(os.path.dirname(os.path.abspath(a.a)), "masks_compare"))
    only_a, only_b = sorted(set(A) - set(B)), sorted(set(B) - set(A))
    rows, unreadable, no_truth, truth_bad, no_photo, pic_fail = [], [], [], [], [], []
    resized = 0
    pooled = Counter()
    for pano in both:
        ia = imread_u(A[pano], cv2.IMREAD_GRAYSCALE)
        ib = imread_u(B[pano], cv2.IMREAD_GRAYSCALE)
        if ia is None or ib is None:
            log(f"  [skip] unreadable mask for {pano}")
            unreadable.append(pano)
            continue
        h, w = ia.shape
        was_resized = ib.shape != ia.shape
        if was_resized:
            resized += 1
            log(f"  [note] {pano}: B is {ib.shape[1]}x{ib.shape[0]}, A is {w}x{h}: B resized to A (nearest)")
            ib = _msk_to_size(ib, h, w)
        truth = None
        if a.truth:
            if pano not in T:
                no_truth.append(pano)
            else:
                truth = imread_u(T[pano], cv2.IMREAD_GRAYSCALE)
                if truth is None:
                    log(f"  [skip] unreadable truth for {pano}")
                    truth_bad.append(pano)
                else:
                    truth = _msk_to_size(truth, h, w)
        c = _msk_pair_counts(ia, ib, truth)
        # pooled sums: pictures with and without truth are both counted in the same columns
        pooled.update(c)
        row = _msk_count_row(c)
        row.update(pano=pano, mask_w=w, mask_h=h, b_resized="yes" if was_resized else "no")
        rows.append(row)
        photo = None
        if a.pano_dir:
            photo = imread_u(os.path.join(a.pano_dir, pano + ".jpg"), REDUCED[_MSK_CMP_PANO_SHRINK])
            if photo is None:
                no_photo.append(pano)
        pic = _msk_compare_picture(ia, ib, photo)
        if not imwrite_u(os.path.join(out_dir, f"{pano}_compare.jpg"), pic,
                         [cv2.IMWRITE_JPEG_QUALITY, cc["jpg_quality"]]):
            log(f"  [error] cannot write the picture of {pano}")
            pic_fail.append(pano)
    funnel_rows = [("masks in A", len(A)), ("also in B", len(both)), ("readable pairs compared", len(rows))]
    if a.truth:
        funnel_rows.append(("... of them with a hand-painted truth", sum(1 for r in rows if "truth_px" in r)))
    text = [funnel_print("masks-compare: panoramas", funnel_rows)]
    text.append(f"in A only (not compared): {len(only_a)}   in B only (not compared): {len(only_b)}")
    text.append(f"B resized to the size of A: {resized}")
    if not rows:
        sys.exit("no readable pair of masks")

    cols = ["pano", "mask_w", "mask_h", "b_resized", "pixels", "both_seen", "unseen_either", "unseen_either_pct",
            "differ", "differ_pct", "road_share_a", "road_share_b", "road_a_only", "road_b_only"]
    with_truth = "truth_px" in pooled or any("truth_px" in r for r in rows)
    if with_truth:
        cols += ["truth_px", "truth_unseen"]
        for k in ("a", "b"):
            cols += [k + "_precision", k + "_recall", k + "_iou", k + "_tp", k + "_fp", k + "_fn"]
    total = _msk_count_row(dict(pooled))
    total.update(pano=_MSK_CMP_ALL, mask_w="", mask_h="", b_resized=resized)
    write_csv(os.path.join(out_dir, "masks_compare.csv"), rows + [total], cols)

    t = total
    text.append("")
    text.append(f"ALL {len(rows)} panoramas pooled (pixels seen in both masks: {t['both_seen']}):")
    text.append(f"  pixels that differ: {t['differ_pct']}%   (road only in A: {t['road_a_only']}, road only in B: {t['road_b_only']})")
    text.append(f"  road share of A: {t['road_share_a']}%   road share of B: {t['road_share_b']}%")
    text.append(f"  pixels not seen in A or in B (not compared): {t['unseen_either']} ({t['unseen_either_pct']}%)")
    worst = sorted(rows, key=lambda r: -(r["differ_pct"] or 0))[: cc["worst_n"]]
    text.append(f"largest difference (first {len(worst)}): " + ", ".join(f"{r['pano']} {r['differ_pct']}%" for r in worst))
    if with_truth:
        n_t = sum(1 for r in rows if "truth_px" in r)
        text.append("")
        text.append(f"TRUTH ({n_t} panoramas; {t['truth_px']} pixels judged, {t['truth_unseen']} truth pixels not seen by A or B):")
        for k, name in (("a", "A"), ("b", "B")):
            text.append(f"  {name}: precision {t[k + '_precision']}  recall {t[k + '_recall']}  IoU {t[k + '_iou']}")
        if t["a_iou"] != "" and t["b_iou"] != "":
            best = "A" if t["a_iou"] > t["b_iou"] else "B" if t["b_iou"] > t["a_iou"] else "neither (equal IoU)"
            text.append(f"  higher IoU: {best}. Only a few painted panoramas = a weak proof: look at the pictures too.")
        text.append(f"panoramas without a truth file: {len(no_truth)}; unreadable truth: {len(truth_bad)}")
    sa, sb = _msk_read_settings(a.a), _msk_read_settings(a.b)
    text.append("")
    if sa and sb:
        text.append(f"A was made with preset {sa.get('preset')}, B with preset {sb.get('preset')}. Settings that differ:")
        diffs = [k for k in sorted(set(sa["settings"]) | set(sb["settings"]))
                 if sa["settings"].get(k) != sb["settings"].get(k)]
        for k in diffs:
            text.append(f"  {k}: A = {sa['settings'].get(k)}   B = {sb['settings'].get(k)}")
        if not diffs:
            text.append("  none (same settings: the masks should be identical)")
    else:
        text.append("masks_settings.json not found in A and / or B (masks made before it existed): settings cannot be compared")
    if unreadable or truth_bad or pic_fail:
        text.append(f"[warn] unreadable pairs {len(unreadable)}, unreadable truth {len(truth_bad)}, pictures not written {len(pic_fail)}")
    if a.pano_dir and no_photo:
        text.append(f"[warn] {len(no_photo)} panoramas not found / unreadable in --pano-dir: their pictures have a grey background")
    full = "\n".join(text)
    log(full)
    with open(os.path.join(out_dir, "masks_compare_summary.txt"), "w", encoding="utf-8") as f:
        f.write(full + "\n")
    log(f"\nDone: results in {out_dir}")
    return 1 if (unreadable or truth_bad or pic_fail) else 0


def register_masks_compare(sub):
    p = sub.add_parser("masks-compare", help="compare two folders of road masks (and measure them against hand-painted masks)")
    p.add_argument("--a", required=True, help="folder A with <pano>_road.png")
    p.add_argument("--b", required=True, help="folder B with <pano>_road.png")
    p.add_argument("--out-dir", default=None, help="default: folder 'masks_compare' next to folder A")
    p.add_argument("--pano-dir", default=None, help="panoramas, so the pictures are drawn on the photo")
    p.add_argument("--truth", default=None, help="folder with hand-painted <pano>_road.png (white = road, black = not road)")
    p.set_defaults(func=cmd_masks_compare)


# =====================================================================================================
# `vehicle-mask`: where is the survey van / camera mount in the panorama? (rigid, always the same pixels)
# =====================================================================================================
def _msk_load_vehicle(path, MH, MW):
    """vehicle png -> (bool array MH x MW, True if it had to be resized). White (> 127) = van. Stops with a clear message if unreadable."""
    img = imread_u(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"cannot read --vehicle-mask {path}")
    resized = img.shape != (MH, MW)
    if resized:
        img = cv2.resize(img, (MW, MH), interpolation=cv2.INTER_NEAREST)   # nearest: stays 0 / 255
    return img > 127, resized


def _msk_veh_pick(files, n):
    """n files evenly spaced over the sorted list (all of them when there are fewer)."""
    if n >= len(files):
        return list(files)
    idx = sorted(set(int(round(i)) for i in np.linspace(0, len(files) - 1, n)))
    return [files[i] for i in idx]


def _msk_veh_still(stack, med_out, still_grey, quantile, block_rows):
    """stack = n x H x W uint8 grey. Returns (median image, bool image: pixel is within still_grey of its median in
    at least `quantile` of the panoramas). Done in blocks of rows so the memory stays small."""
    n, H, W = stack.shape
    still = np.zeros((H, W), bool)
    for r0 in range(0, H, block_rows):
        blk = stack[:, r0:r0 + block_rows, :].astype(np.float32)
        med = np.median(blk, axis=0)
        dev = np.abs(blk - med[None])
        # the 'quantile' deviation: small = the pixel looks the same in almost all panoramas
        still[r0:r0 + block_rows] = np.quantile(dev, quantile, axis=0) <= still_grey
        med_out[r0:r0 + block_rows] = np.clip(med + 0.5, 0, 255).astype(np.uint8)
    return still


def _msk_veh_add(acc, g, sigma):
    """add one grey panorama to the running sums (mean and std over the frames, std of the fine grain)."""
    g = g.astype(np.float64)
    hp = g - cv2.GaussianBlur(g, (0, 0), sigma)       # fine grain: identical in every frame for the van, not for road
    for k, v in (("n", 1), ("s", g), ("s2", g * g), ("h", hp), ("h2", hp * hp)):
        acc[k] = acc.get(k, 0) + v


def _msk_veh_clean(static, black, o, grow):
    """still pixels -> van mask (bool). Open, close, keep pieces attached to the black bottom, grow, fill holes."""
    m = static.astype(np.uint8)
    if o["vehicle_open_px"] > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((o["vehicle_open_px"],) * 2, np.uint8))
    if o["vehicle_close_px"] > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o["vehicle_close_px"],) * 2))
    if o["vehicle_attach_to_black"]:
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        k = o["vehicle_black_dilate"]
        near_black = cv2.dilate(black.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        keep = np.zeros(n, bool)
        keep[np.unique(lab[near_black])] = True                           # pieces that touch the (grown) black band
        keep[st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT] >= m.shape[0] - o["vehicle_bottom_rows"]] = True
        keep[0] = False                                                   # label 0 = background
        m = keep[lab].astype(np.uint8)
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # fill holes: draw the outer outlines filled
    full = np.zeros_like(m)
    cv2.drawContours(full, cs, -1, 1, -1)
    return full > 0


def _msk_veh_polygons(m, add, erase):
    """hand corrections on a bool mask: polygons 'x,y;x,y;...' as fractions 0-1 of width / height. add first, then erase."""
    H, W = m.shape
    img = m.astype(np.uint8)
    for value, polys in ((1, add or []), (0, erase or [])):
        for txt in polys:
            try:
                pts = np.array([[float(v) for v in q.split(",")] for q in txt.split(";")]) * [W, H]
                if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
                    raise ValueError
            except ValueError:
                sys.exit(f"bad polygon '{txt}': write at least 3 points as \"x,y;x,y;x,y\" with x and y between 0 and 1")
            cv2.fillPoly(img, [np.round(pts).astype(np.int32)], int(value))
    return img > 0


def _msk_veh_write(out, mask, bg, extra_lines=()):
    """png + <stem>_preview.jpg (red over bg, a grey image) ; returns True when both were written."""
    prev = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    red = prev.copy()
    red[mask] = (0, 0, 255)
    prev = cv2.addWeighted(prev, 1 - _MSK_VEH_PREVIEW_MIX, red, _MSK_VEH_PREVIEW_MIX, 0)
    ok1 = imwrite_u(out, (mask * 255).astype(np.uint8))
    ok2 = imwrite_u(os.path.splitext(out)[0] + "_preview.jpg", prev, [cv2.IMWRITE_JPEG_QUALITY, _MSK_PREVIEW_QUALITY])
    return ok1 and ok2


def _msk_veh_out_path(out):
    """--out may be a folder or a png path."""
    out = out or "vehicle_mask.png"
    if os.path.isdir(out) or not os.path.splitext(out)[1]:
        out = os.path.join(out, "vehicle_mask.png")
    ensure_dir(os.path.dirname(os.path.abspath(out)) or ".")
    return out


def _msk_veh_geometry(mask, lat, above_lat):
    """text lines: latitude / yaw range of the mask and how much of it lies above `above_lat`. Returns (lines, n_above)."""
    rows, cols = np.where(mask)
    if not len(rows):
        return [], 0
    MH, MW = mask.shape
    lon = (cols + 0.5) / MW * 360.0 - 180.0                           # yaw: 0 = centre column of the panorama
    n_above = int((lat[rows] > above_lat).sum())
    return [f"latitude range: {lat[rows].min():.1f} to {lat[rows].max():.1f} deg",
            f"yaw range: {lon.min():.1f} to {lon.max():.1f} deg (0 = centre column)",
            f"mask pixels above latitude {above_lat} deg: {n_above} ({100.0 * n_above / len(rows):.1f}% of the mask)"], n_above


def cmd_vehicle_mask(a):
    """Find the survey van / camera mount in the panoramas and write it as a mask (255 = vehicle, 0 = other).
    Idea: the camera is rigid on the van, so the van covers the SAME pixels in every panorama while the street changes.
    A pixel is 'still' (van) when (1) its brightness varies little over the frames: std / (mean + 15) < --rel-thr (0.15) AND
    (2) its fine grain is identical in every frame: std of (grey - blurred grey) < --hp-thr (1.5 grey levels; road texture
    is never identical, smooth dark asphalt is), AND (3) it is below latitude --max-lat (-20 deg). The black bottom (the part
    of the sphere the camera does not capture) is added. Clean-up: opening 3x3, closing 15x15, keep ONLY the pieces attached
    to the black bottom (flat road far from it is dropped), grow by --grow pixels (alias --margin), fill holes.
    Optional extra test --still-grey G: |grey - median| <= G in 90 percent of the panoramas must also hold.
    Hand corrections: --add-polygon / --erase-polygon "x,y;x,y;..." (fractions 0-1 of width / height, repeatable),
    applied after the clean-up; later without reading the panoramas again: `vehicle-mask-edit`.
    It works when the panoramas come from ONE continuous drive (same van, same camera) and N >= 20 (default 60) are spread
    over at least 100 m. A mask painted by hand (white = van, any size) works in `masks --vehicle-mask` just the same.
    Reads : --pano-dir (jpg / png; N evenly spaced ones are read at 1/--scale size with IMREAD_REDUCED_COLOR_x).
    Writes: --out (png or folder; default vehicle_mask.png), mask size = panorama / scale, 255 = vehicle;
            <name>_mean.png (mean panorama), <name>_preview.jpg (mask in red on the mean panorama), <name>_summary.txt
            (n panoramas, area share, latitude and yaw range, share of the mask above latitude -40 deg).
    Warns: fewer than CFG masks.vehicle_min_panos usable panoramas; area share outside CFG masks.vehicle_area_share_range;
           any mask pixel above latitude -40 deg (look at the preview: only van parts should be there).
    Example: python damage_pipeline.py vehicle-mask --pano-dir "D:\\data\\panorama images\\section 1" --out D:\\runs\\vehicle_mask3
    """
    o = dict(CFG["masks"])
    for key, opt in (("vehicle_rel_thr", a.rel_thr), ("vehicle_hp_thr", a.hp_thr), ("vehicle_max_lat", a.max_lat),
                     ("vehicle_still_grey", a.still_grey), ("vehicle_grow", a.grow), ("vehicle_n", a.n),
                     ("vehicle_scale", a.scale)):
        if opt is not None:
            o[key] = opt
    if a.no_attach:
        o["vehicle_attach_to_black"] = False
    scale, n_want = o["vehicle_scale"], o["vehicle_n"]
    if scale not in REDUCED:
        sys.exit(f"--scale {scale} not possible: use one of {sorted(REDUCED)}")
    PW, PH = CFG["pano_w"], CFG["pano_h"]
    MW, MH = PW // scale, PH // scale
    files = sorted(set(p for ext in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG")
                       for p in glob.glob(os.path.join(glob.escape(a.pano_dir), "*." + ext))))
    if not files:
        sys.exit(f"no panoramas (.jpg / .png) in --pano-dir {a.pano_dir}")
    picked = _msk_veh_pick(files, n_want)
    log(f"vehicle-mask: {len(files)} panoramas in the folder, reading {len(picked)} evenly spaced ones at 1/{scale} size ({MW}x{MH})")
    acc, stack, unreadable, wrong_size = {}, [], [], []
    for p in picked:
        im = imread_u(p, REDUCED[scale])
        if im is None:
            log(f"  [skip] unreadable {p}")
            unreadable.append(p)
        elif im.shape[:2] != (MH, MW):
            log(f"  [skip] {p}: size {im.shape[1]}x{im.shape[0]} but expected {MW}x{MH} (CFG pano_w x pano_h / scale)")
            wrong_size.append(p)
        else:
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            _msk_veh_add(acc, g, o["vehicle_hp_sigma"])
            if o["vehicle_still_grey"] is not None:
                stack.append(g)                              # only kept when the extra absolute test is asked for
    n_used = acc.get("n", 0)
    funnel_print("vehicle-mask: panoramas", [("picked", len(picked)), ("readable", len(picked) - len(unreadable)),
                                             ("right size, used", n_used)])
    if n_used < 2:
        sys.exit("need at least 2 usable panoramas")
    warns = []
    if n_used < o["vehicle_min_panos"]:
        warns.append(f"only {n_used} usable panoramas (less than {o['vehicle_min_panos']}): the road under the van "
                     f"may look the same in all of them, so road can end up in the mask. Use more panoramas.")
    mean = acc["s"] / n_used
    std = np.sqrt(np.maximum(acc["s2"] / n_used - mean ** 2, 0))
    hp_std = np.sqrt(np.maximum(acc["h2"] / n_used - (acc["h"] / n_used) ** 2, 0))
    lat = 90.0 - (np.arange(MH) + 0.5) / MH * 180.0
    rel = std / (mean + o["vehicle_rel_offset"])               # variation relative to the pixel's own brightness
    static = (rel < o["vehicle_rel_thr"]) & (hp_std < o["vehicle_hp_thr"]) & (lat < o["vehicle_max_lat"])[:, None]
    if stack:
        med = np.zeros((MH, MW), np.uint8)
        static &= _msk_veh_still(np.stack(stack), med, o["vehicle_still_grey"], o["vehicle_still_quantile"],
                                 o["vehicle_block_rows"])
    black = (mean < o["vehicle_black_mean"]) & (std < o["vehicle_black_std"])    # the part the camera does not capture
    static |= black
    mask = _msk_veh_clean(static, black, o, o["vehicle_grow"])
    n_before = int(mask.sum())
    mask = _msk_veh_polygons(mask, a.add_polygon, a.erase_polygon)
    share = 100.0 * mask.mean()
    lo, hi = o["vehicle_area_share_range"]
    if not mask.any():
        warns.append("the mask is EMPTY: nothing stayed the same in all panoramas (raise --rel-thr / --hp-thr?)")
    elif share < lo or share > hi:
        warns.append(f"area share {share:.2f}% is outside the plausible range {lo} to {hi}%: look at the preview "
                     f"(too small = van not found; too large = still road / shadow / sky included)")
    geo, n_above = _msk_veh_geometry(mask, lat, o["vehicle_warn_above_lat"])
    if n_above:
        warns.append(f"{n_above} mask pixels lie above latitude {o['vehicle_warn_above_lat']} deg: road farther than about 3 m "
                     f"may be in the mask. Look at the preview: only parts of the van should be up there.")
    out = _msk_veh_out_path(a.out)
    stem = os.path.splitext(out)[0]
    lines = [f"vehicle-mask summary: {n_used} panoramas used of {len(files)} in the folder "
             f"(unreadable {len(unreadable)}, wrong size {len(wrong_size)})",
             f"mask size {MW}x{MH} (panorama {PW}x{PH} / {scale}), 255 = vehicle",
             f"settings: rel_thr {o['vehicle_rel_thr']}, hp_thr {o['vehicle_hp_thr']}, max_lat {o['vehicle_max_lat']}, "
             f"grow {o['vehicle_grow']}, still_grey {o['vehicle_still_grey']}, attach_to_black {o['vehicle_attach_to_black']}",
             f"still pixels: {int(static.sum())} (black bottom {int(black.sum())}); mask pixels after clean-up: {n_before}; "
             f"after polygons: {int(mask.sum())} (add {len(a.add_polygon)}, erase {len(a.erase_polygon)})",
             f"area share of the panorama: {share:.2f}%"] + geo + ["  [warn] " + w for w in warns]
    text = "\n".join(lines)
    log(text)
    ok = _msk_veh_write(out, mask, np.clip(mean + 0.5, 0, 255).astype(np.uint8))
    ok = imwrite_u(stem + "_mean.png", np.clip(mean + 0.5, 0, 255).astype(np.uint8)) and ok
    with open(stem + "_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    if not ok:
        log("[FAILED] could not write the mask / preview")
        return 1
    log(f"\nDone: {out}  (look at {stem}_preview.jpg; use it with: masks --vehicle-mask \"{out}\")")
    return 0


def cmd_vehicle_mask_edit(a):
    """Change an existing vehicle mask by hand, without reading the panoramas again.
    Reads : --mask (png, white = van); <mask name>_mean.png next to it if it exists (background of the preview, else grey).
    Writes: --out (default: overwrites --mask) and <out name>_preview.jpg (mask in red).
    --add-polygon / --erase-polygon "x,y;x,y;..." as fractions 0-1 of width / height (repeatable; add first, then erase);
    --grow N widens the whole mask by N pixels afterwards.
    Example: python damage_pipeline.py vehicle-mask-edit --mask D:\\runs\\vehicle_mask3\\vehicle_mask.png --erase-polygon "0,0.5;0.2,0.5;0.2,0.8;0,0.8"
    """
    img = imread_u(a.mask, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"cannot read --mask {a.mask}")
    m = _msk_veh_polygons(img > 127, a.add_polygon, a.erase_polygon)
    grow = a.grow if a.grow is not None else CFG["masks"]["vehicle_edit_grow"]
    if grow > 0:
        m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))) > 0
    out = _msk_veh_out_path(a.out or a.mask)
    bg = imread_u(os.path.splitext(a.mask)[0] + "_mean.png", cv2.IMREAD_GRAYSCALE)
    if bg is None or bg.shape != m.shape:
        bg = np.full(m.shape, _MSK_VEH_EDIT_GREY, np.uint8)
    if not _msk_veh_write(out, m, bg):
        log("[FAILED] could not write the mask / preview")
        return 1
    log(f"wrote {out} and {os.path.splitext(out)[0]}_preview.jpg: {100.0 * m.mean():.2f}% of the panorama is masked "
        f"(polygons: add {len(a.add_polygon)}, erase {len(a.erase_polygon)}, grow {grow})")
    return 0


def _msk_veh_polygon_args(p):
    p.add_argument("--add-polygon", action="append", default=[],
                   help='add by hand: "x,y;x,y;..." as fractions 0-1 of width / height (repeatable)')
    p.add_argument("--erase-polygon", action="append", default=[], help="remove by hand, same format (repeatable)")


def register_vehicle_mask(sub):
    p = sub.add_parser("vehicle-mask", help="find the survey van / camera mount in the panoramas -> vehicle_mask.png")
    p.add_argument("--pano-dir", required=True, help="folder of panoramas from ONE continuous drive")
    p.add_argument("--n", type=int, default=None, help="how many panoramas (evenly spaced; default CFG masks.vehicle_n = 60)")
    p.add_argument("--scale", type=int, default=None, help="read at 1/scale size: 1, 2, 4 or 8 (default CFG masks.vehicle_scale = 4)")
    p.add_argument("--out", default=None, help="output png, or a folder (default vehicle_mask.png in the current folder)")
    p.add_argument("--rel-thr", type=float, default=None,
                   help="brightness variation over the panoramas (std / (mean + 15)) below this = still (default 0.15; "
                        "too little covered: 0.2 / 0.25; street covered: 0.1)")
    p.add_argument("--hp-thr", type=float, default=None, help="fine-grain variation (grey levels) below this = identical in every picture (default 1.5)")
    p.add_argument("--max-lat", type=float, default=None, help="only below this latitude (deg, default -20)")
    p.add_argument("--still-grey", type=float, default=None,
                   help="ALSO require |grey - median| <= this in 90 percent of the panoramas (off unless given)")
    p.add_argument("--grow", "--margin", dest="grow", type=int, default=None, help="widen the mask by this many pixels (default 5)")
    p.add_argument("--no-attach", action="store_true", help="also keep still pieces that are not attached to the black bottom")
    _msk_veh_polygon_args(p)
    p.set_defaults(func=cmd_vehicle_mask)


def register_vehicle_mask_edit(sub):
    p = sub.add_parser("vehicle-mask-edit", help="change a vehicle mask by hand (polygons), without reading the panoramas")
    p.add_argument("--mask", required=True, help="vehicle mask png (white = van)")
    p.add_argument("--out", default=None, help="output png (default: overwrite --mask)")
    _msk_veh_polygon_args(p)
    p.add_argument("--grow", type=int, default=None, help="widen the whole mask by this many pixels (default 0)")
    p.set_defaults(func=cmd_vehicle_mask_edit)
# =====================================================================================================
# BLOCK 5 - `locate`: ground position of every detection from the LiDAR ground + pothole dip test
# Ported from locate_detections.py (geometry helpers load_traj / cam_basis / to_pixels / pixel_ray are in block 1).
# =====================================================================================================
CFG_ADD_LOC = {"locate": {
    "win": 3.0,               # half size (m) of the dip map: 6 m x 6 m around the detection
    "cell": 0.1,              # dip map cell (m)
    "ring_min_r": 1.4,        # ground ring for the road plane: from this radius (m) to `win`
    "min_points": 50,         # fewer cloud points than this inside the window -> status few_points
    "min_ring_points": 30,    # fewer ground points in the ring than this -> status no_ground_ring
    "band_lo": -0.05, "band_hi": 0.25,   # points kept for the dip map: depth below the plane, from/to (m)
    "fill_gap_m": 0.25,       # empty map cells nearer than this to a filled cell are filled
    "bg_r0": 1.0, "bg_r1": 2.5,          # background (roughness) is measured in this ring (m)
    "tile_full_scale_m": 0.06,           # dip that is drawn red in the tiles (m)
    "gz_radii": "1.0,2.0",    # ground height = median of ground points inside the first radius (m) that has enough
    "gz_min_pts": 5,          # ... at least this many ground points
    "z_below_cam_min": 0.5, "z_below_cam_max": 5.5,   # cloud points kept: this far below the camera (m)
    "fallback_cam_height": 2.6,   # ground below the camera if the cloud has no ground there (m)
    "min_footprint_r": 0.2,   # smallest footprint radius used for the dip test (m)
    "profile_rows": 2,        # along-road axis from trajectory row-2 to row+2
    "tiles_per_row": 6, "tile_px": 240, "tiles_per_png": 120,   # tile sheet layout (png height limit)
    "chunk": 4000000,         # points read per step from the las/laz (memory)
    "cloud_glob": "*.la[sz]",    # files taken from a cloud folder
}}


def _loc_cfg(key):
    return CFG["locate"].get(key, CFG_ADD_LOC["locate"][key])


# ---------------------------------------------------------------- small numeric helpers
def _loc_fit_ring_plane(px, py, pz):
    """robust plane z = c0 + c1 (x - cx) + c2 (y - cy) through the ring points (4 rounds of 2.5 sigma clipping)."""
    cx, cy = px.mean(), py.mean()
    A = np.c_[np.ones_like(px), px - cx, py - cy]
    keep = np.ones(len(pz), dtype=bool)
    coef = np.zeros(3)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A[keep], pz[keep], rcond=None)
        res = pz - A @ coef
        r = res[keep]
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.005)
        new_keep = np.abs(res) <= 2.5 * s
        if new_keep.sum() < 6:
            break
        keep = new_keep
    res = pz - A @ coef
    return coef, (cx, cy), float(np.sqrt(np.mean(res[keep] ** 2))), 1.0 - keep.sum() / len(pz)


def _loc_grid_median(cid, v, ncells):
    """median of v per cell id (upper median for an even count, as in the original)."""
    out = np.full(ncells, np.nan, dtype=np.float32)
    if cid.size == 0:
        return out
    order = np.lexsort((v, cid))
    c, vv = cid[order], v[order]
    uc, start, count = np.unique(c, return_index=True, return_counts=True)
    out[uc] = vv[start + count // 2]
    return out


def _loc_fill_gaps(arr, max_dist_cells):
    """fill empty cells with the nearest filled cell if it is not farther than max_dist_cells."""
    from scipy import ndimage as ndi
    ok = ~np.isnan(arr)
    if max_dist_cells <= 0 or ok.all() or not ok.any():
        return arr
    dist, idx = ndi.distance_transform_edt(~ok, return_indices=True)
    fill = (~ok) & (dist <= max_dist_cells)
    out = arr.copy()
    out[fill] = arr[idx[0][fill], idx[1][fill]]
    return out


def _loc_smooth_nan(a, size=3):
    """mean filter that ignores NaN; cells with less than 30% valid neighbours stay NaN."""
    from scipy import ndimage as ndi
    val = np.where(np.isnan(a), 0.0, a)
    w = (~np.isnan(a)).astype(np.float64)
    sv, sw = ndi.uniform_filter(val, size), ndi.uniform_filter(w, size)
    return np.where(sw > 0.3, sv / np.maximum(sw, 1e-9), np.nan)


def _loc_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------- cloud near the cameras (one or many files)
def _loc_cloud_files(items, cloud_dir, pattern):
    """--cloud items (files, folders or wildcards) + --cloud-dir folders -> sorted list of unique .las/.laz files."""
    files = []
    for it in list(items or []) + list(cloud_dir or []):
        if os.path.isdir(it):
            files += glob.glob(os.path.join(glob.escape(it), pattern))   # escape: [ ] in folder names
        elif os.path.exists(it):
            files.append(it)               # a real file, even if its name has [ ] (not a wildcard)
        elif any(ch in it for ch in "*?["):
            files += glob.glob(it)
        else:
            files.append(it)
    out, seen = [], set()
    for f in sorted(files):
        k = os.path.abspath(f)
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def _loc_load_nearby(files, cam_xy, cam_z, radius, ground_class, allow_partial=False):
    """Read every file in chunks and keep only the points within `radius` of a camera and in a height band below it.
    A file is added to the cloud only after it was read completely (no silent partial cloud).
    Returns (P (N,3), is_ground (N,), stats). Memory = only the kept points."""
    import traceback
    try:
        import laspy
        from scipy.spatial import cKDTree
    except Exception:
        sys.exit("cannot import laspy / scipy:\n" + traceback.format_exc() + '\nInstall:  pip install "laspy[lazrs]" scipy')
    tree = cKDTree(cam_xy)
    lo, hi = cam_xy.min(axis=0) - radius, cam_xy.max(axis=0) + radius
    zmin, zmax = _loc_cfg("z_below_cam_min"), _loc_cfg("z_below_cam_max")
    xs, ys, zs, gs, stats = [], [], [], [], []
    for fn in files:
        st = dict(file=os.path.basename(fn), points=0, ground=0, near=0, near_ground=0, skipped=False)
        lx, ly, lz, lg = [], [], [], []              # this file only; merged after the file is complete
        try:
            with laspy.open(fn) as f:
                st["points"] = int(f.header.point_count)
                mn, mx = f.header.mins, f.header.maxs
                if mx[0] < lo[0] or mn[0] > hi[0] or mx[1] < lo[1] or mn[1] > hi[1]:
                    st["skipped"] = True       # file box does not touch the camera area: not read
                    stats.append(st)
                    continue
                for pts in f.chunk_iterator(_loc_cfg("chunk")):
                    cls = np.asarray(pts.classification)
                    for _c, _n in zip(*np.unique(cls, return_counts=True)):    # class codes found in the file
                        st.setdefault("classes", Counter())[int(_c)] += int(_n)
                    if ground_class < 0:                  # --ground-class -1: the file is ALREADY ground only
                        cls = np.full(len(cls), -1, dtype=cls.dtype if cls.dtype.kind == "i" else np.int16)
                    st["ground"] += int((cls == ground_class).sum())
                    xy = np.c_[np.asarray(pts.x), np.asarray(pts.y)]
                    d, i = tree.query(xy, distance_upper_bound=radius)
                    ok = np.isfinite(d)
                    if not ok.any():
                        continue
                    z = np.asarray(pts.z)[ok]
                    keep = (z >= cam_z[i[ok]] - zmax) & (z <= cam_z[i[ok]] - zmin)
                    if not keep.any():
                        continue
                    sel = np.nonzero(ok)[0][keep]
                    isg = cls[sel] == ground_class
                    lx.append(xy[sel, 0]); ly.append(xy[sel, 1]); lz.append(z[keep]); lg.append(isg)
                    st["near"] += len(sel)
                    st["near_ground"] += int(isg.sum())
        except Exception:                      # unreadable / truncated file: nothing of it is used
            st["error"] = traceback.format_exc()
            st["near"] = st["near_ground"] = 0
            stats.append(st)
            continue
        xs += lx; ys += ly; zs += lz; gs += lg
        stats.append(st)
    failed = [st for st in stats if "error" in st]
    for st in stats:
        if st["skipped"]:
            log(f"  {st['file']}: {st['points']:,} points, outside the camera area (not read)")
        elif "error" in st:
            log(f"  {st['file']}: [ERROR, file NOT used]\n{st['error']}")
        else:
            gtxt = "all points = ground (--ground-class -1)" if ground_class < 0 else f"class {ground_class}"
            log(f"  {st['file']}: {st['points']:,} points, {st['ground']:,} ground ({gtxt}); "
                f"near the cameras: {st['near']:,} points, {st['near_ground']:,} ground")
            if st.get("classes"):
                log("    classification codes in the file (code: points): " +
                    ", ".join(f"{k}: {v:,}" for k, v in sorted(st["classes"].items())))
    if failed and len(failed) == len(files):
        sys.exit("every cloud file failed to read. First error:\n" + failed[0]["error"] +
                 '\nFor .laz files install:  pip install "laspy[lazrs]"')
    if failed:
        names = ", ".join(st["file"] for st in failed)
        log("!" * 90 + f"\n[WARNING] {len(failed)} of {len(files)} cloud file(s) could NOT be read: {names}\n"
            "The ground cloud is INCOMPLETE: positions and dip tests near the missing tiles are wrong or missing.\n" + "!" * 90)
        if not allow_partial:
            sys.exit("stopped because of the unreadable file(s). Fix them, or run with --allow-partial-cloud.")
    if not xs:
        log(f"[warning] no cloud point at all near the cameras (radius {radius} m, {zmin}-{zmax} m below them): "
            f"wrong cloud, wrong trajectory or different coordinate system?")
        return np.zeros((0, 3)), np.zeros(0, bool), stats
    return np.c_[np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)], np.concatenate(gs), stats


# ---------------------------------------------------------------- dip test of one detection
def _loc_dip_maps(p, r_fp, P, isg, tree_all, ax_, min_dip, snr, slack):
    """Dip map around ground point p. Returns (reason, out):
       reason = 'few_points' / 'no_ground_ring' (out = {}) or None (out = fields for the csv + the maps sm, rsm)."""
    rwin, cell = _loc_cfg("win"), _loc_cfg("cell")
    ii = np.array(tree_all.query_ball_point([p[0], p[1]], rwin * 1.05), dtype=int)
    if len(ii) < _loc_cfg("min_points"):
        return "few_points", {}
    pts, g = P[ii], isg[ii]
    rr = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])
    ring = g & (rr >= _loc_cfg("ring_min_r")) & (rr <= rwin)
    if ring.sum() < _loc_cfg("min_ring_points"):
        return "no_ground_ring", {}
    coef, (pcx, pcy), rms, outf = _loc_fit_ring_plane(pts[ring, 0], pts[ring, 1], pts[ring, 2])
    plane = coef[0] + coef[1] * (pts[:, 0] - pcx) + coef[2] * (pts[:, 1] - pcy)
    dep = plane - pts[:, 2]                                   # positive = below the road plane
    band = (dep >= _loc_cfg("band_lo")) & (dep <= _loc_cfg("band_hi"))
    n = int(round(2 * rwin / cell))
    gx = np.floor((pts[:, 0] - (p[0] - rwin)) / cell).astype(int)
    gy = np.floor((pts[:, 1] - (p[1] - rwin)) / cell).astype(int)
    inb = band & (gx >= 0) & (gx < n) & (gy >= 0) & (gy < n)
    D = _loc_grid_median((gy * n + gx)[inb], dep[inb], n * n).reshape(n, n)
    D = _loc_fill_gaps(D, _loc_cfg("fill_gap_m") / cell)
    sm = _loc_smooth_nan(D, 3)
    jj, ii2 = np.meshgrid(np.arange(n), np.arange(n))
    cxm = (p[0] - rwin) + (jj + 0.5) * cell
    cym = (p[1] - rwin) + (ii2 + 0.5) * cell
    rc = np.hypot(cxm - p[0], cym - p[1])
    inner = rc <= r_fp + slack
    exact = rc <= r_fp
    ann = (rc >= _loc_cfg("bg_r0")) & (rc <= _loc_cfg("bg_r1"))
    nan = float("nan")
    dmax = float(np.nanmax(sm[inner])) if np.isfinite(sm[inner]).any() else nan
    dp90 = float(np.nanpercentile(D[exact], 90)) if np.isfinite(D[exact]).any() else nan
    bg = float(np.nanpercentile(np.abs(sm[ann]), 95)) if np.isfinite(sm[ann]).sum() > 20 else nan
    raw_real = bool(dmax >= min_dip and dmax >= snr * max(bg, 0.01))   # NaN compares False: 'flat'

    # remove what runs ALONG the road (gutter, kerb line, wheel track): subtract the median profile across the
    # road (taken along ~6 m of road, excluding the footprint itself)
    qlat = (cxm - p[0]) * (-ax_[1]) + (cym - p[1]) * ax_[0]
    plen = int(4 * rwin / cell) + 2
    qb = np.clip(np.floor((qlat + 2 * rwin) / cell).astype(int), 0, plen - 1)
    outside = (rc > r_fp + slack) & np.isfinite(D)
    prof = np.full(plen, np.nan)
    for b in np.unique(qb[outside]):
        vals = D[outside & (qb == b)]
        if vals.size >= 8:
            prof[b] = np.median(vals)
    okb = np.isfinite(prof)
    if okb.sum() >= 5:
        prof = np.interp(np.arange(len(prof)), np.nonzero(okb)[0], prof[okb])
        res = D - prof[qb]
    elif np.isfinite(D).any():
        res = D - np.nanmedian(D)
    else:
        res = D.copy()                                        # all NaN: nothing to subtract (no warning)
    rsm = _loc_smooth_nan(res, 3)
    rmax = float(np.nanmax(rsm[inner])) if np.isfinite(rsm[inner]).any() else nan
    rbg = float(np.nanpercentile(np.abs(rsm[ann]), 95)) if np.isfinite(rsm[ann]).sum() > 20 else nan
    real = bool(rmax >= min_dip and rmax >= snr * max(rbg, 0.01))
    out = dict(dmax=dmax, dp90=dp90, bg=bg, rmax=rmax, rbg=rbg, rms=rms, sm=sm, rsm=rsm,
               n_cells=int(np.isfinite(D[inner]).sum()), raw_real=raw_real, real=real)
    return None, out


class _LocTiles:
    """Collects map tiles (6 per row) and writes them as png pages (a png cannot be taller than 65535 px)."""

    def __init__(self, path):
        self.path, self.tiles, self.page = path, [], 0
        self.S, self.ncol, self.per = _loc_cfg("tile_px"), _loc_cfg("tiles_per_row"), _loc_cfg("tiles_per_png")
        self.files = []

    def add(self, img):
        self.tiles.append(img)
        if len(self.tiles) >= self.per:
            self.flush()

    def flush(self):
        if not self.tiles:
            return
        tl = list(self.tiles)
        while len(tl) % self.ncol:                   # last row: fill with grey tiles
            tl.append(np.full((self.S, self.S, 3), 30, np.uint8))
        img = np.vstack([np.hstack(tl[i:i + self.ncol]) for i in range(0, len(tl), self.ncol)])
        self.page += 1
        root, ext = os.path.splitext(self.path)
        fn = self.path if self.page == 1 else f"{root}_p{self.page}{ext}"
        if imwrite_u(fn, img):
            self.files.append(fn)
        else:
            log(f"[error] cannot write {fn}")
        self.tiles = []


def _loc_make_tile(grid, txt, status, r_fp):
    S, rwin = _loc_cfg("tile_px"), _loc_cfg("win")
    pal_stops = [0.0, 0.33, 0.66, 1.0]
    pal = np.array([[70, 20, 20], [230, 130, 40], [40, 220, 250], [40, 40, 255]], dtype=float)  # BGR
    v = np.clip(np.nan_to_num(grid, nan=0.0) / _loc_cfg("tile_full_scale_m"), 0, 1)
    img = np.stack([np.interp(v, pal_stops, pal[:, ch]) for ch in range(3)], axis=-1).astype(np.uint8)
    img[np.isnan(grid)] = (90, 90, 90)
    img = cv2.resize(np.flipud(img), (S, S), interpolation=cv2.INTER_NEAREST)
    cv2.circle(img, (S // 2, S // 2), int(round(r_fp / rwin * S / 2)), (255, 255, 255), 1, cv2.LINE_AA)
    for t_, pos, sc, th in ((txt, (4, 14), 0.42, 1), (status, (4, S - 6), 0.45, 1)):
        cv2.putText(img, t_, pos, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t_, pos, cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), th, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- the command
LOC_COLS = ["cluster_id", "verdict", "label", "det_id", "cls", "score", "pano_image", "x", "y", "z", "dist_m",
            "equiv_diam_m", "depth_search_max_m", "background_p95_m", "res_max_m", "res_bg_p95_m", "depth_p90_m",
            "ring_rms_mm", "n_cells", "status_raw", "status", "site",
            "supported", "combined_sha1"]   # last two appended for `clean` (provenance)


def cmd_locate(a):
    """locate: put every detection on the LiDAR ground; for potholes also the dip test.

    Reads : combined.csv (merge output: pano_image, class, score, pano_x, pano_y, det_id, pano_x1..pano_y2),
            the trajectory csv (one row per panorama), the ground cloud: ONE .las/.laz, SEVERAL files, or a
            folder (--cloud-dir) with tiles (e.g. *_smrf.laz; ground = class 2).
    Writes: <out-dir>/locate_<classes>.csv (or --out-name; `clean` reads det_id, x, y, z from it),
            dipmaps_<classes>.png and residualmaps_<classes>.png (dip test only), locate_<classes>_funnel.txt.
    --positions-only: x, y, z, dist_m, equiv_diam_m, status for ANY class, no dip test (fast; cracks, manholes).
    Example: python damage_pipeline.py locate --dets runs\\combined.csv --traj Record002.csv --cloud-dir D:\\ground_tiles --classes Potholes --out-dir runs\\locate
    """
    from scipy.spatial import cKDTree
    cfg = CFG["locate"]
    min_dip = a.min_dip if a.min_dip is not None else cfg["min_dip"]
    snr = a.snr if a.snr is not None else cfg["snr"]
    site_radius = a.site_radius if a.site_radius is not None else cfg["site_radius"]
    slack = a.slack if a.slack is not None else cfg["slack"]
    radius = a.cloud_radius if a.cloud_radius is not None else cfg["cloud_radius"]
    gcls = a.ground_class if a.ground_class is not None else cfg["ground_class"]
    W = a.pano_width or CFG["pano_w"]
    H = a.pano_height or CFG["pano_h"]
    classes = [c for item in a.classes for c in item.split(",") if c.strip()]
    wanted = {c.strip().lower() for c in classes}
    ensure_dir(a.out_dir)

    traj = load_traj(a.traj)
    by_stem = {os.path.splitext(t["name"])[0]: t for t in traj}
    row_of = {os.path.splitext(t["name"])[0]: i for i, t in enumerate(traj)}
    allrows = read_csv(a.dets)
    for need in ("pano_image", "class", "pano_x", "pano_y", "det_id"):
        if allrows and need not in allrows[0]:
            sys.exit(f"{a.dets}: column '{need}' is missing")
    sel = [r for r in allrows if r["class"].strip().lower() in wanted]
    dets, stem_of = [], {}
    lower = {}
    for k_ in by_stem:
        lower.setdefault(k_.lower(), []).append(k_)
    n_ci = 0
    for r in sel:
        s = r["pano_image"] if r["pano_image"] in by_stem else pano_stem(r["pano_image"])
        if s not in by_stem:                       # last resort: case-insensitive (only if not ambiguous)
            cand = lower.get(s.lower(), [])
            if len(cand) == 1:
                s = cand[0]
                n_ci += 1
        if s in by_stem:
            stem_of[id(r)] = s
            dets.append(r)
    n_all, n_cls, n_tr = len(allrows), len(sel), len(dets)
    if n_ci:
        log(f"[note] {n_ci} detections matched their panorama only case-insensitively")
    import hashlib
    with open(a.dets, "rb") as fh:
        sha = hashlib.sha1(fh.read()).hexdigest()   # provenance: `clean` checks det_id belongs to this combined.csv
    log(f"{n_tr} detections of {classes} (of {n_cls} in the csv; {n_cls - n_tr} have a panorama that is not in the trajectory)")
    if not dets:
        if n_cls == 0:
            # nothing of these classes in the csv (for example no potholes in this section): that is a result, not an error
            log(f"no detections of {classes} in the csv: nothing to locate, no file written")
            return 0
        sys.exit("no detections matched a panorama in the trajectory (check names)")

    files = _loc_cloud_files(a.cloud, a.cloud_dir, a.cloud_glob or _loc_glob())
    if not files:
        sys.exit("no cloud file found (--cloud file(s) / folder, or --cloud-dir folder)")
    stems = sorted(set(stem_of[id(d)] for d in dets))
    cam_xy = np.array([by_stem[s]["c"][:2] for s in stems])
    cam_z = np.array([by_stem[s]["c"][2] for s in stems])
    log(f"reading {len(files)} cloud file(s) near {len(stems)} panoramas ...")
    P, isg, _stats = _loc_load_nearby(files, cam_xy, cam_z, radius, gcls, a.allow_partial_cloud)
    if len(P) == 0:
        sys.exit("no cloud points near the detections' panoramas")
    log(f"  total near the cameras: {len(P):,} points, {isg.mean() * 100:.0f}% ground")
    gP = P[isg]
    if len(gP) == 0:
        sys.exit(f"no ground points (class {gcls}) near the detections")
    tree_g = cKDTree(gP[:, :2])
    tree_all = None if a.positions_only else cKDTree(P[:, :2])    # positions-only never needs it

    radii = [float(v) for v in str(_loc_cfg("gz_radii")).split(",")]
    gz_n = _loc_cfg("gz_min_pts")

    def ground_z(x, y):
        for rad in radii:
            ii = tree_g.query_ball_point([x, y], rad)
            if len(ii) >= gz_n:
                return float(np.median(gP[ii, 2]))
        return float("nan")

    def intersect(c, d, z0):
        """ray c + t d against the ground; up to 5 rounds (height of the ground under the hit point).
        Returns p, z, supported (ground points under p), converged."""
        if d[2] >= -1e-6:
            return None, None, False, False
        z, supported, converged = z0, True, False
        for _ in range(5):
            p = c + (z - c[2]) / d[2] * d
            g = ground_z(p[0], p[1])
            if not np.isfinite(g):
                supported = False          # no ground points under the hit: keep the previous height
                break
            if abs(g - z) < 0.01:
                z, converged = g, True
                break
            z = g
        return c + (z - c[2]) / d[2] * d, z, supported, converged

    rows, st_cnt = [], Counter()
    t_raw, t_res = _LocTiles(os.path.join(a.out_dir, f"dipmaps_{'_'.join(classes).lower()}.png")), \
        _LocTiles(os.path.join(a.out_dir, f"residualmaps_{'_'.join(classes).lower()}.png"))
    rt_err = 0.0
    for k, d in enumerate(dets, 1):
        s = stem_of[id(d)]
        t = by_stem[s]
        c, basis = t["c"], cam_basis(t["f"], t["u"])
        px, py = _loc_float(d["pano_x"]), _loc_float(d["pano_y"])
        row = dict(cluster_id=k, verdict="pothole", label=k, det_id=d["det_id"], cls=d["class"], score=d["score"],
                   pano_image=d["pano_image"], combined_sha1=sha, supported="")
        if not (np.isfinite(px) and np.isfinite(py)):
            row.update(x="", y="", status="no_pixel")
            rows.append(row)
            continue
        z0 = ground_z(c[0], c[1])
        z0 = z0 if np.isfinite(z0) else c[2] - _loc_cfg("fallback_cam_height")
        p, z, supported, converged = intersect(c, pixel_ray(px, py, basis, W, H), z0)
        if p is None or not np.isfinite(z):
            row.update(x="", y="", status="no_ground_hit")
            rows.append(row)
            continue
        row["supported"] = 1 if supported else 0
        st_cnt["unsupported"] += (not supported)
        if not supported and a.drop_unsupported:
            row.update(x="", y="", z="", status="unsupported")
            rows.append(row)
            continue
        st_cnt["not_converged"] += (not converged and supported)
        bx, by = to_pixels((p - c)[None, :], basis, W, H)
        ex = abs(float(bx[0]) - px)
        ex = min(ex, W - ex)                       # wrap-around at the panorama seam
        rt_err = max(rt_err, float(np.hypot(ex, float(by[0]) - py)))
        # footprint polygon from the four box corners, on the plane of the hit point
        poly = []
        for cx_, cy_ in ((d.get("pano_x1"), d.get("pano_y1")), (d.get("pano_x2"), d.get("pano_y1")),
                         (d.get("pano_x2"), d.get("pano_y2")), (d.get("pano_x1"), d.get("pano_y2"))):
            fx, fy = _loc_float(cx_), _loc_float(cy_)
            if not (np.isfinite(fx) and np.isfinite(fy)):
                continue
            dd = pixel_ray(fx, fy, basis, W, H)
            if dd[2] >= -1e-6:
                continue
            poly.append((c + (z - c[2]) / dd[2] * dd)[:2])
        diam = 0.0
        if len(poly) == 4:
            q = np.array(poly)
            area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
            diam = 2 * np.sqrt(area / np.pi)
        r_fp = max(diam / 2, _loc_cfg("min_footprint_r"))
        dist = float(np.hypot(p[0] - c[0], p[1] - c[1]))
        row.update(x=round(float(p[0]), 3), y=round(float(p[1]), 3), z=round(z, 3), dist_m=round(dist, 2),
                   equiv_diam_m=round(float(diam), 2))
        if a.positions_only:
            row.update(status="position")
            rows.append(row)
            continue

        r0 = row_of[s]
        pr = _loc_cfg("profile_rows")
        j0, j1 = max(r0 - pr, 0), min(r0 + pr, len(traj) - 1)
        ax_ = traj[j1]["c"][:2] - traj[j0]["c"][:2]
        ax_ = ax_ / (np.linalg.norm(ax_) + 1e-9)
        reason, o = _loc_dip_maps(p, r_fp, P, isg, tree_all, ax_, min_dip, snr, slack)
        if reason:
            row.update(status=reason, depth_p90_m="")
            rows.append(row)
            continue
        row.update(depth_search_max_m=round(o["dmax"], 3),
                   depth_p90_m=round(o["dp90"], 3) if np.isfinite(o["dp90"]) else "",
                   background_p95_m=round(o["bg"], 3), res_max_m=round(o["rmax"], 3),
                   res_bg_p95_m=round(o["rbg"], 3), ring_rms_mm=round(o["rms"] * 1000, 1), n_cells=o["n_cells"],
                   status_raw="dip" if o["raw_real"] else "flat", status="dip" if o["real"] else "flat")
        rows.append(row)
        t_raw.add(_loc_make_tile(o["sm"], f"{d['det_id']} {o['dmax'] * 100:.1f}cm bg{o['bg'] * 100:.1f}"
                                 if np.isfinite(o["dmax"]) else d["det_id"], row["status_raw"], r_fp))
        t_res.add(_loc_make_tile(o["rsm"], f"{d['det_id']} res {o['rmax'] * 100:.1f}cm bg{o['rbg'] * 100:.1f}"
                                 if np.isfinite(o["rmax"]) else d["det_id"], row["status"], r_fp))

    # ---- the same pothole is often seen in several consecutive panoramas: group by ground position
    meas = [r for r in rows if r.get("x") not in ("", None)]
    if meas:
        xy_ = np.array([[r["x"], r["y"]] for r in meas])
        parent = list(range(len(meas)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i, j in cKDTree(xy_).query_pairs(site_radius):
            parent[find(i)] = find(j)
        roots = {}
        for i, r in enumerate(meas):
            r["site"] = roots.setdefault(find(i), len(roots) + 1)

    tag = "_".join(classes).lower()
    csv_path = os.path.join(a.out_dir, a.out_name or f"locate_{tag}.csv")
    write_csv(csv_path, rows, LOC_COLS)
    t_raw.flush()
    t_res.flush()

    # ---- printed summaries
    log(f"\nround-trip pixel error (pixel -> ground -> pixel; checks the arithmetic only, ~0 expected): {rt_err:.2f} px")
    if not a.positions_only:
        log(f"{'det_id':<9}{'dist m':>7}{'diam m':>8}{'raw cm':>8}{'bg cm':>7}  raw  | {'res cm':>7}{'bg cm':>7}  status")
        for r in rows:
            if r.get("status") in ("dip", "flat"):
                log(f"{r['det_id']:<9}{r['dist_m']:>7}{r['equiv_diam_m']:>8}{r['depth_search_max_m'] * 100:>8.1f}"
                    f"{r['background_p95_m'] * 100:>7.1f}  {r['status_raw']:<5}| {r['res_max_m'] * 100:>7.1f}"
                    f"{r['res_bg_p95_m'] * 100:>7.1f}  {r['status']}")
            else:
                log(f"{r['det_id']:<9}  {r.get('status')}")
    st = [r.get("status") for r in rows]
    n_nopix, n_nohit = st.count("no_pixel"), st.count("no_ground_hit")
    n_few, n_ring = st.count("few_points"), st.count("no_ground_ring")
    n_uns = st.count("unsupported")                # only with --drop-unsupported
    f_rows = [("detections in the csv", n_all), ("chosen classes", n_cls), ("panorama found in the trajectory", n_tr),
              ("valid pixel position (no_pixel)", n_tr - n_nopix),
              ("ray reaches the ground (no_ground_hit)", n_tr - n_nopix - n_nohit)]
    if a.drop_unsupported:
        f_rows.append(("ground points under the hit (unsupported dropped)", n_tr - n_nopix - n_nohit - n_uns))
    else:
        f_rows.append((f"ground points under the hit (unsupported={st_cnt['unsupported']}, kept)",
                       n_tr - n_nopix - n_nohit))
    if not a.positions_only:
        f_rows += [("enough cloud points in the window (few_points)", n_tr - n_nopix - n_nohit - n_uns - n_few),
                   ("ground ring found (no_ground_ring)", n_tr - n_nopix - n_nohit - n_uns - n_few - n_ring)]
    log("")
    funnel_print("locate funnel", f_rows, os.path.join(a.out_dir, f"locate_{tag}_funnel.txt"))
    log(f"  positions with no ground points under the hit (height from the previous step): {st_cnt['unsupported']}; "
        f"intersection not converged in 5 steps: {st_cnt['not_converged']}")
    if a.positions_only:
        log(f"\npositions: {st.count('position')} of {len(rows)} detections reached the ground")
    else:
        log(f"\nraw test: {[r.get('status_raw') for r in rows].count('dip')} dip;  "
            f"after removing the along-road profile: {st.count('dip')} dip")
        log(f"summary: {st.count('dip')} dip, {st.count('flat')} flat, "
            f"{len(st) - st.count('dip') - st.count('flat')} not measurable (of {len(st)})")
    if meas:
        sites = {}
        for r in meas:
            sites.setdefault(r["site"], []).append(r)
        dip_sites = [k for k, v in sites.items() if any(m.get("status") == "dip" for m in v)]
        log(f"\nunique sites (detections within {site_radius} m merged): {len(sites)}; "
            f"sites with a dip in at least one detection: {len(dip_sites)}")
        for k in sorted(sites):
            v = sites[k]
            if len(v) > 1:
                log(f"  site {k}: " + ", ".join(f"{m['det_id']}({m['status']})" for m in v))
    log(f"wrote {csv_path}" + "".join(f"\nwrote {f}" for f in t_raw.files + t_res.files))
    return 0


def _loc_glob():
    return _loc_cfg("cloud_glob")


def register_locate(sub):
    p = sub.add_parser("locate", help="ground position of every detection (LiDAR); pothole dip test",
                       description=cmd_locate.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dets", required=True, help="merged detections csv (combined.csv)")
    p.add_argument("--traj", required=True)
    p.add_argument("--cloud", nargs="+", default=[], help="one or more .las/.laz files, folders or wildcards")
    p.add_argument("--cloud-dir", nargs="+", default=[], help="folder(s) with ground tiles (all .las/.laz inside)")
    p.add_argument("--cloud-glob", default=None, help="file pattern inside a folder (default CFG)")
    p.add_argument("--allow-partial-cloud", action="store_true",
                   help="go on if some cloud files cannot be read (default: stop)")
    p.add_argument("--drop-unsupported", action="store_true",
                   help="no position (status 'unsupported') when there are no ground points under the ray hit")
    p.add_argument("--classes", nargs="+", default=["Potholes"], help="bucket names: Cracks Potholes Manholes")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--out-name", default=None, help="csv file name (default locate_<classes>.csv)")
    p.add_argument("--pano-width", type=int, default=None)
    p.add_argument("--pano-height", type=int, default=None)
    p.add_argument("--min-dip", type=float, default=None, help="dip (m) that counts as a depression (CFG)")
    p.add_argument("--snr", type=float, default=None, help="dip must exceed this x the background level (CFG)")
    p.add_argument("--positions-only", action="store_true",
                   help="only the ground position of every detection (fast; no dip maps)")
    p.add_argument("--site-radius", type=float, default=None, help="detections closer than this (m) are one site (CFG)")
    p.add_argument("--slack", type=float, default=None, help="extra search radius (m) for position errors (CFG)")
    p.add_argument("--cloud-radius", type=float, default=None, help="read cloud points this close to a camera (m) (CFG)")
    p.add_argument("--ground-class", type=int, default=None, help="classification code of ground (CFG, 2). Use -1 when the file is already ground only (all points are used)")
    p.set_defaults(func=cmd_locate)

# =====================================================================================================
# BLOCK 6 - `clean`: one detector box = one damage (port of clean_damages5.py)
# =====================================================================================================
CFG_ADD_CLN = {
    "clean": {
        # output rdd code written to damages_clean.csv for each group (pci.py reads this column)
        "rdd_out": {"linear": "D00", "alligator": "D20", "pothole": "D40", "manhole": "D50"},
        "reduce": 2,            # size of the drawn panoramas (1 = full, 2 = half, 4 = quarter)
        "tint_max": 40.0,       # --draw: colour the ground up to this distance, m
        "z_fallback_max_m": 30.0,   # no z for a detection: nearest locate point to its camera, at most this far (m)
        "big_cluster": 8,       # summary: report clusters with MORE members than this (chains of boxes)
        "merge_mode": "chain",  # step 6: "chain" = union-find (A-B, B-C join A,B,C) | "greedy" = best score first,
                                #         a box joins a damage only when it overlaps the BEST box of that damage
    },
}

# drawing constants (BGR colours); not thresholds
_CLN_LABEL = {"linear": "crack", "alligator": "alligator", "pothole": "pothole", "manhole": "manhole"}
_CLN_COLOR = {"linear": (0, 220, 255), "alligator": (255, 0, 255), "pothole": (0, 140, 255), "manhole": (255, 150, 0)}
# pothole = orange (red is used for parked cars / not road)
_CLN_LEGEND = [("road", (150, 150, 150)), ("not road", (70, 70, 70)), ("parked car", (40, 40, 200)),
               ("crack (longitudinal / transverse)", (0, 220, 255)), ("alligator", (255, 0, 255)),
               ("pothole", (0, 140, 255)), ("manhole", (255, 150, 0))]
_CLN_COLS = ["det_id", "num", "cls", "rdd_class", "group", "shape", "x", "y", "length_m", "width_m", "area_m2",
             "centerline_m", "score", "pano", "dist_m", "n_panos", "all_det_ids"]


def _cln_cfg():
    """CFG['clean'] with the keys of CFG_ADD_CLN added (safe to call many times)."""
    for k, v in CFG_ADD_CLN["clean"].items():
        CFG["clean"].setdefault(k, v)
    return CFG["clean"]


def _cln_check_join(loc_rows, comb_by_id, sha, label):
    """the locate csv is joined to combined.csv by det_id only: make sure it was made from THIS combined.csv"""
    if not loc_rows:
        return
    shas = {(r.get("combined_sha1") or "").strip() for r in loc_rows} - {""}
    if shas:
        if shas != {sha}:
            sys.exit(f"{label} was made from another combined.csv (sha1 {sorted(shas)[0][:10]}.. but this combined.csv "
                     f"is {sha[:10]}..): run locate again")
        log(f"  {label}: combined_sha1 matches the combined.csv")
        return
    cols = loc_rows[0].keys()
    if "pano_image" not in cols and "score" not in cols:
        log(f"[warn] {label} has no combined_sha1, pano_image or score column: the det_id join cannot be checked")
        return
    bad = []
    for r in loc_rows:
        c = comb_by_id.get(r.get("det_id"))
        if c is None:
            continue
        pi = (r.get("pano_image") or "").strip()
        if pi and pi != (c.get("pano_image") or "").strip():
            bad.append(f"{r['det_id']}: pano_image {pi} vs {c.get('pano_image')}")
            continue
        sc = (r.get("score") or "").strip()
        if sc:
            try:
                if abs(float(sc) - float(c["score"])) > 1e-3:
                    bad.append(f"{r['det_id']}: score {sc} vs {c['score']}")
            except (ValueError, KeyError):
                bad.append(f"{r['det_id']}: score {sc!r} not comparable with {c.get('score')!r}")
    if bad:
        sys.exit(f"{label} does not match combined.csv: {len(bad)} det_id rows differ (pano_image / score). Examples: "
                 + "; ".join(bad[:5]) + ". Run locate again.")
    log(f"  {label}: pano_image / score of every det_id agree with combined.csv")


def _cln_draw_legend(img, items, x, y, scale=0.5, box=14):
    """small legend: a colour square + name per line, on a dark panel"""
    th = max(int(round(scale * 2)), 1)
    lh = int(box * 1.6)
    w = int(max(len(s) for s, _ in items) * 9.5 * scale / 0.5) + box + 24
    h = lh * len(items) + 10
    x2, y2 = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    img[y:y2, x:x2] = (img[y:y2, x:x2] * 0.35).astype(img.dtype)
    for i, (name, col) in enumerate(items):
        yy = y + 8 + i * lh
        cv2.rectangle(img, (x + 8, yy), (x + 8 + box, yy + box), col, -1)
        cv2.rectangle(img, (x + 8, yy), (x + 8 + box, yy + box), (255, 255, 255), 1)
        cv2.putText(img, name, (x + 16 + box, yy + box - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th,
                    cv2.LINE_AA)


def _cln_size_of(poly):
    """(length, width, area) of a ground polygon from its minimum rotated rectangle.
    Length = long side, or the diagonal when the box is about square (long < 2 x short)."""
    r = poly.minimum_rotated_rectangle
    xy = np.asarray(r.exterior.coords)[:4]
    s = sorted([float(np.hypot(*(xy[1] - xy[0]))), float(np.hypot(*(xy[2] - xy[1])))])
    short, long_ = s
    length = long_ if long_ >= 2 * short else float(np.hypot(short, long_))
    return length, short, poly.area


def _cln_counts(items, groups):
    """items -> {group: n}; a missing group (unmapped class) counts as 'unmapped'."""
    c = Counter((d.get("group") or "unmapped") for d in items)
    out = {g: c.get(g, 0) for g in groups}
    out["unmapped"] = c.get("unmapped", 0)
    return out


def _cln_step(steps, label, items, groups):
    """record one funnel step and print its split by group (with what the step removed per group)."""
    cnt = _cln_counts(items, groups)
    prev = steps[-1][2] if steps else None
    steps.append((label, len(items), cnt))
    cols = list(groups) + (["unmapped"] if cnt["unmapped"] or (prev and prev["unmapped"]) else [])
    parts = []
    for g in cols:
        rem = (prev[g] - cnt[g]) if prev else 0
        parts.append(f"{g} {cnt[g]}" + (f" (-{rem})" if prev and rem else ""))
    log(f"  step {label}: {len(items)} left | " + "   ".join(parts))


def _cln_group_table(steps, groups):
    """text table: one row per step, one column per group, 'count (-removed)'."""
    any_un = any(s[2]["unmapped"] for s in steps)
    cols = list(groups) + (["unmapped"] if any_un else [])
    w = max(len(s[0]) for s in steps)
    head = f"  {'':<{w}}  {'total':>7}" + "".join(f"  {c:>14}" for c in cols)
    lines = ["Funnel split by group  (count, in brackets what this step removed)", "", head]
    prev = None
    for label, n, cnt in steps:
        cells = []
        for g in cols:
            rem = (prev[g] - cnt[g]) if prev else 0
            cells.append(f"{cnt[g]}" + (f" (-{rem})" if prev and rem > 0 else ""))
        lines.append(f"  {label:<{w}}  {n:7d}" + "".join(f"  {c:>14}" for c in cells))
        prev = cnt
    return "\n".join(lines)


def _cln_tint_ground(img, t, zg, road, x0, y0, cs, max_d, alpha=0.38, rows=256):
    """colour every ground pixel of the panorama: green where the ground point is road, red where it is not"""
    H, W = img.shape[:2]
    r_, f_, u_ = cam_basis(t["f"], t["u"])
    cam = t["c"]
    lon = ((np.arange(W, dtype=np.float32) + 0.5) / W - 0.5) * 2 * np.pi
    sl, cl = np.sin(lon), np.cos(lon)
    green = np.array([60, 200, 60], np.float32)
    red = np.array([40, 40, 220], np.float32)
    for r0 in range(H // 2, H, rows):
        r1 = min(r0 + rows, H)
        lat = (0.5 - (np.arange(r0, r1, dtype=np.float32) + 0.5) / H) * np.pi
        cla, sla = np.cos(lat)[:, None], np.sin(lat)[:, None]
        # ray = cos(lat) sin(lon) r + cos(lat) cos(lon) f + sin(lat) u   (same as pixel_ray)
        dx = cla * sl * r_[0] + cla * cl * f_[0] + sla * u_[0]
        dy = cla * sl * r_[1] + cla * cl * f_[1] + sla * u_[1]
        dz = cla * sl * r_[2] + cla * cl * f_[2] + sla * u_[2]
        down = dz < -1e-4
        tt = np.where(down, (zg - cam[2]) / np.where(down, dz, -1), 0)
        gx, gy = cam[0] + tt * dx, cam[1] + tt * dy
        dist = tt * np.sqrt(dx * dx + dy * dy)
        use = down & (dist >= 2.0) & (dist <= max_d)          # < 2 m = the survey van itself
        rr = np.floor((gy - y0) / cs).astype(np.int64)        # floor (not int()): -0.4 cells is outside
        cc = np.floor((gx - x0) / cs).astype(np.int64)
        inside = use & (rr >= 0) & (rr < road.shape[0]) & (cc >= 0) & (cc < road.shape[1])
        is_road = np.zeros_like(use)
        is_road[inside] = road[rr[inside], cc[inside]]
        block = img[r0:r1].astype(np.float32)
        for msk, col in ((use & is_road, green), (use & ~is_road, red)):
            block[msk] = block[msk] * (1 - alpha) + col * alpha
        img[r0:r1] = block.astype(np.uint8)


def _cln_gallery(out_dir, damages, traj, pano_dir, W, H, tile=420):
    """each damage in a normal camera view (gnomonic) cut from its best panorama around its box"""
    out = ensure_dir(os.path.join(out_dir, "gallery"))
    by_pano = defaultdict(list)
    for d in damages:
        by_pano[d["pano_image"]].append(d)
    tiles, unreadable = {}, 0
    for pano, ds in by_pano.items():
        img = imread_u(os.path.join(pano_dir, traj[pano]["name"]), cv2.IMREAD_COLOR)
        if img is None:
            log(f"  [gallery] cannot read {traj[pano]['name']} in {pano_dir}: {len(ds)} damages without picture")
            unreadable += len(ds)
            continue
        sx, sy = img.shape[1] / W, img.shape[0] / H
        for d in ds:
            x1, y1, x2, y2 = (float(d[k]) for k in ("pano_x1", "pano_y1", "pano_x2", "pano_y2"))
            lon0 = ((x1 + x2) / 2 / W - 0.5) * 2 * np.pi
            lat0 = (0.5 - (y1 + y2) / 2 / H) * np.pi
            ang = max((x2 - x1) / W * 2 * np.pi, (y2 - y1) / H * np.pi)
            fov = float(np.clip(ang * 2.2, np.radians(25), np.radians(100)))
            fpx = tile / 2 / np.tan(fov / 2)
            # camera axes for a view looking at (lon0, lat0)
            fwd = np.array([np.cos(lat0) * np.sin(lon0), np.cos(lat0) * np.cos(lon0), np.sin(lat0)])
            right = np.array([np.cos(lon0), -np.sin(lon0), 0.0])
            up = np.cross(right, fwd)
            u, v = np.meshgrid(np.arange(tile) - tile / 2 + 0.5, np.arange(tile) - tile / 2 + 0.5)
            ray = fwd[None, None] * fpx + right[None, None] * u[..., None] - up[None, None] * v[..., None]
            ray /= np.linalg.norm(ray, axis=2, keepdims=True)
            lon = np.arctan2(ray[..., 0], ray[..., 1])
            lat = np.arcsin(np.clip(ray[..., 2], -1, 1))
            mx = ((lon / (2 * np.pi) + 0.5) * W % W) * sx
            my = ((0.5 - lat / np.pi) * H) * sy
            view = cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)

            def to_view(px, py):
                lo = (px / W - 0.5) * 2 * np.pi
                la = (0.5 - py / H) * np.pi
                r_ = np.array([np.cos(la) * np.sin(lo), np.cos(la) * np.cos(lo), np.sin(la)])
                z_ = r_ @ fwd
                return (tile / 2 + fpx * (r_ @ right) / z_, tile / 2 - fpx * (r_ @ up) / z_)

            border = [(x, y1) for x in np.linspace(x1, x2, 20)] + [(x2, y) for y in np.linspace(y1, y2, 20)] + \
                     [(x, y2) for x in np.linspace(x2, x1, 20)] + [(x1, y) for y in np.linspace(y2, y1, 20)]
            pts = np.array([to_view(px, py) for px, py in border]).round().astype(np.int32)
            col = _CLN_COLOR[d["group"]]
            cv2.polylines(view, [pts], True, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.polylines(view, [pts], True, col, 2, cv2.LINE_AA)
            size = f"{d['length']:.1f} m" if d["group"] == "linear" else \
                f"{d['area']:.1f} m2" if d["group"] == "alligator" else ""
            for txt, yy in ((f"#{d['num']} {_CLN_LABEL[d['group']]} {size}".strip(), 22),
                            (f"score {float(d['score']):.2f}  {d['dist']:.1f} m  {d['n_panos']} pano(s)", tile - 10)):
                cv2.putText(view, txt, (8, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(view, txt, (8, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col if yy == 22 else (255, 255, 255), 1,
                            cv2.LINE_AA)
            tiles[d["num"]] = view
    nums = sorted(tiles)
    for s in range(0, len(nums), 12):
        grp = [tiles[n] for n in nums[s:s + 12]]
        while len(grp) < 12:
            grp.append(np.full((tile, tile, 3), 50, np.uint8))
        sheet = np.vstack([np.hstack(grp[r * 4:(r + 1) * 4]) for r in range(3)])
        fn = os.path.join(out, f"sheet_{s // 12 + 1:03d}.jpg")
        if not imwrite_u(fn, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            log(f"  [error] cannot write {fn}")
    log(f"gallery: {len(nums)} damages on {math.ceil(len(nums) / 12)} sheets in {out}"
        + (f"   ({unreadable} damages had no readable panorama)" if unreadable else ""))


def _cln_draw_map(out_dir, damages, m, road, x0, y0, cs, piece_m=60.0, zoom=2):
    """the road from above, in pieces of piece_m metres: grey road, red parked cars, damage boxes"""
    out = ensure_dir(os.path.join(out_dir, "map"))
    car = m["car"].astype(bool) if "car" in m.files else np.zeros_like(road)
    full = m["road_full"].astype(bool) if "road_full" in m.files else road
    H, W = road.shape
    base = np.full((H, W, 3), 35, np.uint8)
    base[full] = (70, 70, 70)
    base[road] = (150, 150, 150)
    base[car & full] = (40, 40, 200)
    base = cv2.resize(base[::-1], (W * zoom, H * zoom), interpolation=cv2.INTER_NEAREST)  # north up

    def px(x, y):
        return (x - x0) / cs * zoom, (H - (y - y0) / cs) * zoom

    for d in damages:
        P = np.array([px(x, y) for x, y in d["poly"].exterior.coords]).round().astype(np.int32)
        col = _CLN_COLOR[d["group"]]
        cv2.polylines(base, [P], True, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(base, [P], True, col, 2, cv2.LINE_AA)
        cx, cy = px(d["x"], d["y"])
        cv2.putText(base, str(d["num"]), (int(cx) + 6, int(cy) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3,
                    cv2.LINE_AA)
        cv2.putText(base, str(d["num"]), (int(cx) + 6, int(cy) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    cols = np.flatnonzero(full.any(axis=0))
    c0, c1 = (cols.min(), cols.max()) if len(cols) else (0, W - 1)
    step = max(int(piece_m / cs), 1)
    n = 0
    for s in range(c0, c1 + 1, step):
        sub_cols = slice(s * zoom, min(s + step, W) * zoom)
        rows = np.flatnonzero(full[:, s:min(s + step, W)].any(axis=1))
        if not len(rows):
            continue
        r0, r1 = max(H - rows.max() - 15, 0), min(H - rows.min() + 15, H)
        piece = base[r0 * zoom:r1 * zoom, sub_cols].copy()
        x_from = x0 + s * cs
        # room for the legend above the road
        pad = np.full((len(_CLN_LEGEND) * 22 + 34, piece.shape[1], 3), 35, np.uint8)
        piece = np.vstack([pad, piece])
        cv2.putText(piece, f"x {x_from:.0f}-{x_from + piece_m:.0f} m (EPSG:25832), north up",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        _cln_draw_legend(piece, _CLN_LEGEND, 4, 24)
        n += 1
        fn = os.path.join(out, f"map_{n:03d}.png")
        if not imwrite_u(fn, piece):
            log(f"  [error] cannot write {fn}")
    log(f"map: {n} pieces of {piece_m:g} m in {out}")


def _cln_mask_rings(mk, x0, y0, cs):
    """outlines of a boolean mask as lists of world points (a point every 0.2 m)"""
    cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for cnt in cnts:
        c = cnt[:, 0, :].astype(float)
        if len(c) < 3:
            continue
        ring = np.c_[x0 + (c[:, 0] + 0.5) * cs, y0 + (c[:, 1] + 0.5) * cs]
        ring = np.vstack([ring, ring[:1]])
        seg = [ring[0]]
        for p_, q_ in zip(ring[:-1], ring[1:]):
            n_ = max(int(np.hypot(*(q_ - p_)) / 0.2), 1)
            seg += list(p_ + (q_ - p_) * np.linspace(0, 1, n_ + 1)[1:, None])
        rings.append(np.array(seg))
    return rings


def _cln_draw(a, damages, traj, m, road, x0, y0, cs, ztree, zz, W, H, pano_dir, reduce_, tint_max):
    """the kept boxes on the panoramas (every view of a damage carries the same #number)"""
    out = ensure_dir(os.path.join(a.out_dir, "draw"))
    per_pano = defaultdict(list)
    for d in damages:
        for m_ in d["members"]:
            per_pano[m_["pano_image"]].append((d, m_))
    # ground lines to draw: GREEN = road edge (border of the visible road mask, it bends around the parked
    # cars), RED = parked cars on the road (removed from the road)
    lines_ = [(r_, (60, 220, 60)) for r_ in _cln_mask_rings(road, x0, y0, cs)] if road is not None else []
    if m is not None and "car" in m.files:
        full_ = m["road_full"].astype(bool) if "road_full" in m.files else road
        lines_ += [(r_, (40, 40, 230)) for r_ in _cln_mask_rings(m["car"].astype(bool) & full_, x0, y0, cs)]
    epts = np.vstack([r_ for r_, _ in lines_]) if lines_ else np.zeros((0, 2))
    eid = np.concatenate([np.full(len(r_), i) for i, (r_, _) in enumerate(lines_)]) if lines_ else np.zeros(0, int)
    for k, (pano, items) in enumerate(sorted(per_pano.items()), 1):
        t = traj[pano]
        img = imread_u(os.path.join(pano_dir, t["name"]), REDUCED[reduce_])
        if img is None:
            log(f"  cannot read {t['name']} in {pano_dir}")
            continue
        Wi, Hi = img.shape[1], img.shape[0]
        sc = Wi / W                                  # box pixels (full panorama) -> drawn image
        ref_w = W / 2           # font size was tuned for the half-size (reduce 2) drawing
        fs = 1.4 * img.shape[1] / ref_w
        th = max(int(round(3 * img.shape[1] / ref_w)), 2)
        fp = os.path.join(a.pano_road_dir, pano + "_road.png") if a.pano_road_dir else ""
        pm = imread_u(fp, cv2.IMREAD_GRAYSCALE) if fp and os.path.exists(fp) else None
        if getattr(a, "no_tint", False):
            pass                # --no-tint: the plain photo, only the damage boxes are drawn
        elif pm is not None:      # colour straight from the photo road mask
            pm = cv2.resize(pm, (Wi, Hi), interpolation=cv2.INTER_NEAREST)
            for val, col in ((255, (60, 200, 60)), (0, (40, 40, 220))):
                sel_ = pm == val
                img[sel_] = (img[sel_].astype(np.float32) * 0.62 + np.array(col, np.float32) * 0.38).astype(np.uint8)
        elif road is not None:
            _, gi0 = ztree.query(t["c"][:2], k=min(5, len(zz)))
            _cln_tint_ground(img, t, float(np.median(zz[np.atleast_1d(gi0)])), road, x0, y0, cs, tint_max)
        if a.road_lines and len(epts):
            cam = t["c"]
            near = np.hypot(epts[:, 0] - cam[0], epts[:, 1] - cam[1]) <= 20.0
            if near.any():
                _, gi = ztree.query(cam[:2], k=min(5, len(zz)))
                zg_cam = float(np.median(zz[np.atleast_1d(gi)]))
                pts = epts[near]
                dvec = np.c_[pts[:, 0] - cam[0], pts[:, 1] - cam[1], np.full(len(pts), zg_cam - cam[2])]
                dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
                px, py = to_pixels(dvec, cam_basis(t["f"], t["u"]), Wi, Hi)
                ids = eid[near]
                for e in np.unique(ids):
                    sel_ = ids == e
                    P_ = np.c_[px[sel_], py[sel_]]
                    # split where consecutive points are not neighbours (gaps, seam)
                    brk = np.flatnonzero((np.abs(np.diff(P_[:, 0])) > Wi / 8) | (np.abs(np.diff(P_[:, 1])) > Hi / 8)) + 1
                    for s_ in np.split(P_, brk):
                        if len(s_) >= 2:
                            s_ = s_.round().astype(np.int32)
                            cv2.polylines(img, [s_], False, (0, 0, 0), th + 3, cv2.LINE_AA)
                            cv2.polylines(img, [s_], False, lines_[int(e)][1], th, cv2.LINE_AA)
        for d, m_ in items:
            col = _CLN_COLOR[d["group"]]
            x1, y1, x2, y2 = (float(m_[k_]) * sc for k_ in ("pano_x1", "pano_y1", "pano_x2", "pano_y2"))
            for off in (0, -Wi, Wi):          # boxes crossing the left/right seam
                a1, a2 = int(x1 + off), int(x2 + off)
                if a2 < 0 or a1 > Wi:
                    continue
                cv2.rectangle(img, (a1, int(y1)), (a2, int(y2)), (0, 0, 0), th + 3)
                cv2.rectangle(img, (a1, int(y1)), (a2, int(y2)), col, th)
                size = f"{d['length']:.1f} m" if d["group"] == "linear" else \
                    f"{d['area']:.1f} m2" if d["group"] == "alligator" else ""
                txt = f"#{d['num']} {_CLN_LABEL[d['group']]} {size}".strip()
                cv2.putText(img, txt, (a1, int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 4, cv2.LINE_AA)
                cv2.putText(img, txt, (a1, int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
        _cln_draw_legend(img, [("road (photo road mask)" if a.pano_road_dir else "road", (60, 200, 60)),
                               ("not road (pavement, walkway, verge, car)", (40, 40, 220))] + _CLN_LEGEND[3:],
                         10, 10, scale=fs * 0.55, box=int(22 * fs))
        fn = os.path.join(out, pano + ".jpg")
        if not imwrite_u(fn, img, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            log(f"  [error] cannot write {fn}")
            continue
        log(f"  drawn {k}/{len(per_pano)}  {pano}: {len(items)} boxes")


def cmd_clean(a):
    """clean: one detector box = one damage. Clear, on the road, each damage once, sized from its box.

    Reads   combined.csv (panorama boxes from `merge`), the locate csv (det_id,x,y,z: ground height), the
            trajectory csv, the LiDAR road mask (npz: road, x0, y0, cell [, car, road_full]) and, optionally,
            the photo road masks <pano>_road.png (255 road / 0 not road / 128 not seen).
    Steps   0 all rows | 1 known class (unknown classes are COUNTED and listed, not silently dropped)
            2 score >= min_score | 3 view: a camera, a ground projection, not nearer than dmin, not farther
            than dmax (four numbers) | 4 on the road (photo mask if --pano-road-dir, else LiDAR centre)
            5 size: crack >= min_length m, alligator >= min_area m2 | 6 each damage once (union-find on ground
            overlap >= overlap x the smaller box; it can CHAIN boxes, the cluster sizes are reported)
            7 min_panos (only if > 1).  Each step is printed in total and split by group.
    Writes  damages_clean.csv, damages_clean.geojson, clean_summary.txt in --out-dir; with --draw draw/<pano>.jpg,
            with --gallery gallery/sheet_NNN.jpg, with --map map/map_NNN.png
    Size    linear: long side of the ground box (diagonal if the box is nearly square); alligator: box area
            (an upper bound); pothole / manhole: box area.
    Example python damage_pipeline.py clean --combined D:\\run\\combined.csv --locate D:\\run\\locate.csv --traj D:\\run\\traj.csv --road-mask D:\\run\\road_mask.npz --out-dir D:\\run\\clean --gallery
    """
    try:
        from scipy.spatial import cKDTree
        from shapely.geometry import Polygon
        from shapely.strtree import STRtree
        import shapely
    except ImportError as e:
        sys.exit(f"missing package for `clean`: {e}  (pip install shapely scipy)")
    if int(shapely.__version__.split(".")[0]) < 2:
        sys.exit(f"shapely {shapely.__version__} is too old (STRtree.query must return indices): pip install -U shapely")
    log(f"shapely {shapely.__version__} ok")
    import hashlib

    cfg = _cln_cfg()

    def opt(v, key):
        return cfg[key] if v is None else v

    min_score, dmin, dmax = opt(a.min_score, "min_score"), opt(a.dmin, "dmin"), opt(a.dmax, "dmax")
    min_length, min_area = opt(a.min_length, "min_length"), opt(a.min_area, "min_area")
    overlap, min_panos = opt(a.overlap, "overlap"), opt(a.min_panos, "min_panos")
    road_share, tint_max, reduce_ = opt(a.road_share, "road_share"), opt(a.tint_max, "tint_max"), opt(a.reduce, "reduce")
    W = a.pano_w if a.pano_w is not None else CFG["pano_w"]
    H = a.pano_h if a.pano_h is not None else CFG["pano_h"]
    gmap, bucket, rdd_out = CFG["classes"]["group"], CFG["classes"]["bucket"], cfg["rdd_out"]
    groups = list(dict.fromkeys(gmap.values()))
    for g in groups:
        if g not in bucket or g not in rdd_out or g not in _CLN_COLOR:
            sys.exit(f"group '{g}' needs an entry in CFG classes.bucket, clean.rdd_out and the drawing colours")

    if not a.road_mask and not a.pano_road_dir:
        sys.exit("clean: a road filter is mandatory: give --road-mask (LiDAR) and / or --pano-road-dir (photo masks)")
    traj = {os.path.splitext(t["name"])[0]: t for t in load_traj(a.traj)}
    zs, bad_z = {}, 0
    loc_rows = read_csv(a.locate)
    for r in loc_rows:
        if r.get("z") not in ("", None):
            try:
                v = (float(r["x"]), float(r["y"]), float(r["z"]))
            except ValueError:
                bad_z += 1
                continue
            if all(math.isfinite(c) for c in v):
                zs[r["det_id"]] = v
            else:
                bad_z += 1
    if bad_z:
        log(f"[warn] {bad_z} locate rows with a bad x / y / z were ignored")
    if not zs:
        sys.exit(f"no ground height (z) in {a.locate}")
    zxy = np.array([v[:2] for v in zs.values()])
    zz = np.array([v[2] for v in zs.values()])
    ztree = cKDTree(zxy)
    if a.road_mask:
        m = np.load(a.road_mask)
        road, x0, y0, cs = m["road"].astype(bool), float(m["x0"]), float(m["y0"]), float(m["cell"])
    else:
        m = road = x0 = y0 = cs = None
        log("[warn] no --road-mask: road decided by the photo masks only; a detection without a road PNG is DROPPED "
            "(no LiDAR fallback); no LiDAR road area, no --road-lines, no --map, no LiDAR tint")
        if a.road_lines:
            log("[warn] --road-lines needs --road-mask: skipped")
        if a.map:
            log("[warn] --map needs --road-mask: skipped")
        if a.draw and not a.pano_road_dir:
            log("[warn] --draw needs --road-mask or --pano-road-dir: skipped")

    def on_road(x, y):
        r, c = int(math.floor((y - y0) / cs)), int(math.floor((x - x0) / cs))   # floor: -0.4 cells is outside
        return 0 <= r < road.shape[0] and 0 <= c < road.shape[1] and bool(road[r, c])

    rows = read_csv(a.combined)
    with open(a.combined, "rb") as f_:
        sha = hashlib.sha1(f_.read()).hexdigest()
    comb_by_id = {r["det_id"]: r for r in rows}
    _cln_check_join(loc_rows, comb_by_id, sha, "locate csv")
    ids_ = {x["det_id"] for x in loc_rows}
    n_nolocate = sum(1 for r in rows if r["det_id"] not in ids_)
    log(f"  {n_nolocate} detections of the combined csv have no row in the locate csv")
    n_unsup = sum(1 for r in loc_rows if (r.get("supported") or "").strip().lower() in ("0", "false", "no"))
    if loc_rows and "supported" in loc_rows[0]:
        log(f"  locate rows with supported = 0: {n_unsup} (kept, only counted)")
    dip = {}
    if a.require_dip and not a.potholes_locate:
        sys.exit("--require-dip needs --potholes-locate")
    if a.potholes_locate:
        prow = read_csv(a.potholes_locate)
        _cln_check_join(prow, comb_by_id, sha, "potholes locate csv")
        for r in prow:
            res = (r.get("res_max_m") or "").strip()
            try:
                res_cm = float(res) * 100.0
            except ValueError:
                res_cm = None
            dip[r["det_id"]] = dict(status=(r.get("status") or "").strip() or "not_run", res_cm=res_cm,
                                    site=(r.get("site") or "").strip())
        log(f"  pothole dip csv: {len(dip)} rows")
    steps = []
    log(f"clean: {len(rows)} rows in {a.combined}")
    allrows = []
    unknown = Counter()
    for r in rows:
        cls = (r.get("rdd_class") or "").strip()
        g = gmap.get(cls)
        if g is None:
            unknown[cls or "(blank)"] += 1
        allrows.append(dict(r, group=g))
    _cln_step(steps, "0 detections in the combined csv", allrows, groups)
    dets = [d for d in allrows if d["group"]]
    _cln_step(steps, "1 type: class known in CFG classes.group", dets, groups)
    unk_text = ""
    if unknown:
        unk_lines = ["Rows removed in step 1 because their rdd_class is not in CFG['classes']['group']:"]
        unk_lines += [f"  {c:<12} {n:6d}" for c, n in unknown.most_common()]
        unk_text = "\n".join(unk_lines)
        log(unk_text)
    dets = [d for d in dets if float(d["score"]) >= min_score]
    _cln_step(steps, f"2 score >= {min_score:g}", dets, groups)

    # step 3: the view. Every way out is counted.
    with_cam, with_z, with_ground, not_near, kept = [], [], [], [], []
    zcap = cfg["z_fallback_max_m"]
    n_zcap = 0
    n_cam = n_ground = n_degen = n_near = n_far = n_zfall = 0
    zfall_far = 0.0
    for d in dets:
        t = traj.get(d["pano_image"])
        if t is None:
            n_cam += 1
            continue
        with_cam.append(d)
        if d["det_id"] in zs:
            zg = zs[d["det_id"]][2]
        else:
            dist_z, i = ztree.query(t["c"][:2])      # no z for this detection: nearest ground point to the camera
            if dist_z > zcap:                        # too far to trust: drop and count
                n_zcap += 1
                continue
            zg = float(zz[i])
            n_zfall += 1
            zfall_far = max(zfall_far, float(dist_z))
        with_z.append(d)
        box = [float(d[k]) for k in ("pano_x1", "pano_y1", "pano_x2", "pano_y2")]
        P = box_to_ground(box, t["c"], t["f"], t["u"], zg, W, H)
        if P is None:
            n_ground += 1
            continue
        poly = Polygon(P)
        if not poly.is_valid or poly.area <= 0:
            poly = poly.convex_hull
        if poly.area <= 0 or poly.geom_type != "Polygon":      # a line or a point: no size
            n_degen += 1
            continue
        with_ground.append(d)
        c = poly.centroid
        dist = float(np.hypot(c.x - t["c"][0], c.y - t["c"][1]))
        if dist < dmin:
            n_near += 1
            continue
        not_near.append(d)
        if dist > dmax:
            n_far += 1
            continue
        L, Wd, A = _cln_size_of(poly)
        d.update(poly=poly, x=c.x, y=c.y, dist=dist, length=L, width=Wd, area=A)
        kept.append(d)
    dets = kept
    log(f"  step 3 detail: no camera {n_cam}, no ground (ray not down) {n_ground}, degenerate ground box {n_degen}, "
        f"no ground height {n_zcap}, nearer than dmin ({dmin:g} m) {n_near}, farther than dmax ({dmax:g} m) {n_far}")
    if n_zfall:
        log(f"  step 3 note: {n_zfall} detections have no z in the locate csv: z of the ground point nearest to "
            f"the camera was used (farthest such point {zfall_far:.1f} m from its camera; cap {zcap:g} m)")
    if n_cam:
        log(f"[warn] {n_cam} detections have no camera in the trajectory (check --traj)")
    _cln_step(steps, "3a camera found in the trajectory", with_cam, groups)
    _cln_step(steps, f"3b ground height known (locate z, or nearest locate point <= {zcap:g} m)", with_z, groups)
    _cln_step(steps, "3c ground box found (corner rays go down)", with_ground, groups)
    _cln_step(steps, f"3d not nearer than dmin = {dmin:g} m", not_near, groups)
    _cln_step(steps, f"3e not farther than dmax = {dmax:g} m", kept, groups)

    # step 4: on the road
    if a.pano_road_dir:
        cache, no_mask = {}, 0

        def photo_road_share(d):
            pano = d["pano_image"]
            if pano not in cache:
                fp = os.path.join(a.pano_road_dir, pano + "_road.png")
                cache[pano] = imread_u(fp, cv2.IMREAD_GRAYSCALE) if os.path.exists(fp) else None
                if cache[pano] is None and os.path.exists(fp):
                    log(f"  [warn] cannot read road mask {fp}: treated as missing")
            pm = cache[pano]
            if pm is None:
                return None
            s = pm.shape[1] / W
            x1, y1, x2, y2 = (float(d[k]) * s for k in ("pano_x1", "pano_y1", "pano_x2", "pano_y2"))
            xs = np.arange(int(np.floor(x1)), int(np.ceil(x2)) + 1) % pm.shape[1]     # wraps at the seam
            ys = np.clip(np.arange(int(np.floor(y1)), int(np.ceil(y2)) + 1), 0, pm.shape[0] - 1)
            win = pm[np.ix_(ys, xs)]
            seen = win != 128
            return float((win[seen] == 255).mean()) if seen.any() else 0.0

        keep = []
        if m is None:
            # no LiDAR fallback: a detection without a road PNG is dropped and counted in its own row
            with_png = []
            for d in dets:
                if photo_road_share(d) is None:
                    no_mask += 1
                else:
                    with_png.append(d)
            dets = with_png
            _cln_step(steps, "4a road mask (PNG) exists for the panorama", dets, groups)
            if no_mask:
                log(f"[warn] {no_mask} detections DROPPED: no road PNG in {a.pano_road_dir} for their panorama "
                    f"and no --road-mask")
        for d in dets:
            sh = photo_road_share(d)
            if sh is None:
                no_mask += 1
                if on_road(d["x"], d["y"]):
                    keep.append(d)
            elif sh >= road_share:
                keep.append(d)
        dets = keep
        _cln_step(steps, f"4{'b' if m is None else ''} on the road in the PHOTO (>= {road_share:.0%} of the box is road)", dets, groups)
        if no_mask and m is not None:
            log(f"[warn] {no_mask} detections had no road PNG: the LiDAR mask was used for them")
    else:
        dets = [d for d in dets if on_road(d["x"], d["y"])]
        _cln_step(steps, "4 centre on the road (LiDAR mask; parked cars excluded if the mask has them)", dets, groups)
    dets = [d for d in dets if not ((d["group"] == "linear" and d["length"] < min_length) or
                                    (d["group"] == "alligator" and d["area"] < min_area))]
    _cln_step(steps, f"5 size: crack >= {min_length:g} m, alligator >= {min_area:g} m2", dets, groups)

    # 6 once: join views of the same damage (same group, ground boxes overlapping, different panoramas allowed)
    # NOTE: this is union-find, so it CHAINS: A touches B and B touches C joins all three. Sizes are reported.
    par = list(range(len(dets)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    by_group = defaultdict(list)
    for i, d in enumerate(dets):
        by_group[d["group"]].append(i)
    merge_mode = getattr(a, "merge_mode", None) or cfg["merge_mode"]
    for g, idx in by_group.items():
        polys = [dets[i]["poly"] for i in idx]
        tree = STRtree(polys)
        if merge_mode == "greedy":
            # no chaining: highest score first (ties: nearer to the camera); a box joins the damage of a seed
            # only when it overlaps the SEED box itself; every box joins one seed only
            order = sorted(range(len(idx)), key=lambda k: (-float(dets[idx[k]]["score"]), dets[idx[k]]["dist"]))
            taken = set()
            for k in order:
                if k in taken:
                    continue
                taken.add(k)
                for j in tree.query(polys[k]):
                    j = int(j)
                    if j in taken:
                        continue
                    inter = polys[k].intersection(polys[j]).area
                    if inter >= overlap * min(polys[k].area, polys[j].area):
                        taken.add(j)
                        par[find(idx[j])] = find(idx[k])
            continue
        for k, i in enumerate(idx):
            for j in tree.query(polys[k]):
                j = int(j)
                if j <= k:
                    continue
                inter = polys[k].intersection(polys[j]).area
                if inter >= overlap * min(polys[k].area, polys[j].area):
                    par[find(i)] = find(idx[j])
    clusters = defaultdict(list)
    for i in range(len(dets)):
        clusters[find(i)].append(dets[i])
    damages = []
    for members in clusters.values():
        best = max(members, key=lambda d: (float(d["score"]), -d["dist"]))
        damages.append(dict(best, n_panos=len({d["pano_image"] for d in members}), members=members))
    sizes = sorted((len(c) for c in clusters.values()), reverse=True)
    big = cfg["big_cluster"]
    n_big = sum(s > big for s in sizes)
    _cln_step(steps, f"6 each damage once (views joined, {merge_mode})", damages, groups)
    if dip:
        for d in damages:
            if d["group"] != "pothole":
                continue
            best_ = dip.get(d["det_id"], dict(status="not_run", res_cm=None, site=""))
            dips = [dip[m_["det_id"]] for m_ in d["members"] if dip.get(m_["det_id"], {}).get("status") == "dip"]
            if dips:      # any member with a dip makes the pothole a dip; take the deepest one
                best_ = max(dips, key=lambda x: -1 if x["res_cm"] is None else x["res_cm"])
            d["dip_status"], d["dip_res_cm"], d["dip_site"] = best_["status"], best_["res_cm"], best_["site"]
        cnt_dip = Counter(d["dip_status"] for d in damages if d["group"] == "pothole")
        log(f"  pothole dip status of the damages: {dict(cnt_dip)}")
    if a.require_dip:
        damages = [d for d in damages if d["group"] != "pothole" or d.get("dip_status") == "dip"]
        _cln_step(steps, "6b pothole dip test (--require-dip: only status 'dip')", damages, groups)
    if min_panos > 1:
        damages = [d for d in damages if d["n_panos"] >= min_panos]
        _cln_step(steps, f"7 seen from >= {min_panos} panoramas", damages, groups)
    damages.sort(key=lambda d: (d["y"], d["x"]))      # numbers run by y, then x (not along the road)
    for k, d in enumerate(damages, 1):
        d["num"] = k

    ensure_dir(a.out_dir)
    out_rows = []
    for d in damages:
        g = d["group"]
        out_rows.append(dict(det_id=d["det_id"], num=d["num"], cls=bucket[g], rdd_class=rdd_out[g], group=g,
                             shape="box", x=f"{d['x']:.2f}", y=f"{d['y']:.2f}", length_m=f"{d['length']:.2f}",
                             width_m=f"{d['width']:.2f}", area_m2=f"{d['area']:.3f}",
                             centerline_m=f"{d['length']:.2f}" if g == "linear" else "", score=d["score"],
                             pano=d["pano_image"], dist_m=f"{d['dist']:.1f}", n_panos=d["n_panos"],
                             all_det_ids=" ".join(m_["det_id"] for m_ in d["members"])))
    cols_out = list(_CLN_COLS)
    if dip:
        cols_out += ["dip_status", "dip_res_cm", "dip_site"]
        for r_, d in zip(out_rows, damages):
            if d["group"] == "pothole":
                r_["dip_status"] = d["dip_status"]
                r_["dip_res_cm"] = "" if d["dip_res_cm"] is None else f"{d['dip_res_cm']:.1f}"
                r_["dip_site"] = d["dip_site"]
    write_csv(os.path.join(a.out_dir, "damages_clean.csv"), out_rows, cols_out)
    fc = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::25832"}},
          "features": [{"type": "Feature", "geometry": {"type": "Polygon",
                                                        "coordinates": [[list(map(float, p)) for p in d["poly"].exterior.coords]]},
                        "properties": {"num": d["num"], "group": d["group"], "length_m": round(d["length"], 2),
                                       "area_m2": round(d["area"], 3), "score": float(d["score"]),
                                       "n_panos": d["n_panos"],
                                       **({"dip_status": d.get("dip_status", ""),
                                           "dip_res_cm": d.get("dip_res_cm"), "dip_site": d.get("dip_site", "")}
                                          if dip else {})}}
                       for d in damages]}
    with open(os.path.join(a.out_dir, "damages_clean.geojson"), "w") as f:
        json.dump(fc, f)

    road_area = road.sum() * cs * cs if road is not None else None
    ftext = funnel_print("CLEAN DAMAGES (one detector box = one damage)", [(s[0], s[1]) for s in steps])
    cnt = Counter(d["group"] for d in damages)
    lin = sum(d["length"] for d in damages if d["group"] == "linear")
    alg = sum(d["area"] for d in damages if d["group"] == "alligator")
    top = sorted(damages, key=lambda d: -len(d["members"]))[:5]
    lines = ["", _cln_group_table(steps, groups), ""]
    if unk_text:
        lines += [unk_text, ""]
    lines += [f"step 3 detail: no camera {n_cam}, no ground (ray not down) {n_ground}, degenerate ground box {n_degen}, "
              f"no ground height {n_zcap}, nearer than dmin ({dmin:g} m) {n_near}, farther than dmax ({dmax:g} m) {n_far}",
              f"step 6 clusters (boxes joined into one damage): {len(sizes)} clusters, largest cluster {sizes[0] if sizes else 0} "
              f"boxes, clusters with more than {big} members: {n_big}   (union-find chains boxes: A-B and B-C "
              f"join A, B and C even when A and C do not touch)"]
    if top and len(top[0]["members"]) > 1:
        lines.append("largest clusters (damage #: boxes / panoramas): " +
                     ", ".join(f"#{d['num']}: {len(d['members'])} / {d['n_panos']}" for d in top))
    lines += ["", f"road area in the mask: {road_area:,.0f} m2" if road_area is not None
              else "road area: not available (no --road-mask)",
              f"linear cracks (longitudinal + transverse): {cnt['linear']}, {lin:,.0f} m",
              f"alligator areas: {cnt['alligator']}, {alg:,.0f} m2"
              + (f" = {100 * alg / max(road_area, 1):.1f}% of the road" if road_area is not None else "")
              + " (box areas: an upper bound)",
              f"potholes: {cnt['pothole']}    manholes: {cnt['manhole']}",
              f"seen from 1 / 2 / 3+ panoramas: {sum(d['n_panos'] == 1 for d in damages)} / "
              f"{sum(d['n_panos'] == 2 for d in damages)} / {sum(d['n_panos'] >= 3 for d in damages)}",
              "", f"next: python pci.py units --outlines {os.path.join(a.out_dir, 'damages_clean.csv')} --edges <road_edges.csv> "
                  f"--out-dir <pci folder> --type-source model"]
    text = ftext + "\n" + "\n".join(lines)
    log("\n".join(lines))
    with open(os.path.join(a.out_dir, "clean_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    pano_dir = a.pano_dir or os.path.dirname(os.path.abspath(a.traj))
    if a.draw and (m is not None or a.pano_road_dir):
        _cln_draw(a, damages, traj, m, road, x0, y0, cs, ztree, zz, W, H, pano_dir, reduce_, tint_max)
    if a.gallery:
        _cln_gallery(a.out_dir, damages, traj, pano_dir, W, H)
    if a.map and m is not None:
        _cln_draw_map(a.out_dir, damages, m, road, x0, y0, cs)
    return 0


def register_clean(sub):
    p = sub.add_parser("clean", help="one detector box = one damage -> damages_clean.csv (+ gallery / draw / map)",
                       description=cmd_clean.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--combined", required=True, help="combined.csv (from merge)")
    p.add_argument("--locate", required=True, help="locate csv (ground height z of each detection)")
    p.add_argument("--traj", required=True)
    p.add_argument("--road-mask", default=None, help="road_mask_visible.npz (or road_mask.npz); optional if --pano-road-dir is given")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--min-score", type=float, default=None)
    p.add_argument("--dmin", type=float, default=None)
    p.add_argument("--dmax", type=float, default=None)
    p.add_argument("--min-length", type=float, default=None)
    p.add_argument("--min-area", type=float, default=None)
    p.add_argument("--overlap", type=float, default=None,
                   help="two ground boxes are the same damage when their overlap is >= this share of the smaller box")
    p.add_argument("--merge-mode", choices=["chain", "greedy"], default=None,
                   help="step 6: chain (default, union-find, can join a long run of boxes into ONE damage) or greedy "
                        "(best score first; a box joins only a damage whose best box it overlaps: no chains)")
    p.add_argument("--min-panos", type=int, default=None)
    p.add_argument("--potholes-locate", default=None,
                   help="locate csv of the pothole dip run (det_id, status, res_max_m, site): adds dip_status, "
                        "dip_res_cm, dip_site to damages_clean.csv")
    p.add_argument("--require-dip", action="store_true", help="drop potholes whose dip_status is not 'dip'")
    p.add_argument("--pano-w", type=int, default=None)
    p.add_argument("--pano-h", type=int, default=None)
    p.add_argument("--draw", action="store_true", help="also draw the kept boxes on the panoramas")
    p.add_argument("--pano-dir", default=None, help="folder of the panoramas (default: the folder of --traj)")
    p.add_argument("--reduce", type=int, default=None, choices=[1, 2, 4], help="size of the drawn panoramas (2 = half)")
    p.add_argument("--pano-road-dir", default=None, help="folder of <panorama>_road.png from `masks`")
    p.add_argument("--road-share", type=float, default=None, help="share of the box that must be road (photo masks)")
    p.add_argument("--tint-max", type=float, default=None, help="colour the ground up to this distance, m")
    p.add_argument("--no-tint", action="store_true",
                   help="--draw: do NOT colour the road (green) / not-road (red) on the panoramas, draw only the damage boxes")
    p.add_argument("--road-lines", action="store_true", help="also draw the green edge / red car outlines")
    p.add_argument("--gallery", action="store_true", help="every damage in its own split view (needs the panoramas)")
    p.add_argument("--map", action="store_true", help="top-down map pieces of the road with the damages")
    p.set_defaults(func=cmd_clean)
# =====================================================================================================
# BLOCK 6b - `damage-map`: top-down maps of the clean damages (overview strips + detail tiles) and a 3D export
# Needs from other blocks: _loc_cloud_files (b5), _CLN_COLOR and _cln_draw_legend (b6), load_traj (b1).
# =====================================================================================================
CFG_ADD_MAP = {"map": {
    "cell": 0.05,             # detail tile: metres per cloud cell (5 cm -> 800 px for a 40 m tile)
    "overview_cell": 0.1,     # overview strip: metres per pixel
    "corridor": 25.0,         # only cloud points this close (m) to a damage or to the trajectory are read for the maps / z
    "tile_m": 40.0,           # detail tile size (m)
    "strip_m": 300.0,         # overview strip length (m) along the longer direction of the street
    "zoom": 1,                # detail tiles: pixels per cell (1 or 2; 2 = tile image twice as big)
    "background": "intensity",   # intensity | height | none
    "z_k": 5,                 # z of a damage = median z of this many nearest cloud points
    "z_max_points": 3000000,  # at most this many cloud points are kept in memory for z (random subsample)
    "out_dist": 2.0,          # damage farther than this (m) from the nearest cloud point = 'outside the cloud'
    "chunk": 2000000,         # points read per step from the las/laz (memory)
    "raster_budget_px": 40000000,   # pixels of all rasters filled in ONE pass over the cloud (12 bytes per pixel)
    "cloud_glob": "*.la[sz]",       # files taken from a cloud folder
    "ov_margin_m": 20.0,      # overview: free space (m) around the damages / trajectory (smaller than corridor is ok)
    "ov_max_px": 16000,       # an overview image is never bigger than this in width or height
    "tick_ov_m": 50.0, "tick_tile_m": 10.0,      # coordinate tick spacing (m)
    "pct_lo": 2.0, "pct_hi": 98.0,               # grey stretch between these percentiles
    "grey_min": 45, "grey_max": 235, "dark": 22,    # grey of the lowest / highest value; dark = cell without a point
    "crack_min_px": 3, "crack_max_px": 12, "crack_px_per_m": 1.5,   # overview crack dot: radius = px_per_m x length
    "manhole_ring_px": 9, "pothole_ring_px": 14, "ring_thick_px": 2,   # overview rings (pixels, fixed size)
    "tile_outline_black": 3, "tile_outline_col": 2, "fill_alpha": 0.3,   # detail tiles: footprint outline (px)
    "style": "lidar-intensity",   # lidar-intensity | lidar-height | schematic-light | schematic-dark | density | all
    "single": True,           # ONE picture of the whole street (rotated, street runs left to right)
    "single_width": 6000,     # width of the single picture (px); a longer street gets a coarser pixel, never split
    "footprint_cell": 0.25,   # road footprint from the cloud: cell size (m) ...
    "footprint_min_pts": 3,   # ... a cell is road if it holds at least this many points
    "footprint_close_m": 0.75, "footprint_speck_m": 0.5,   # close holes smaller than this, remove specks smaller than this (m)
    "road_halfwidth": 7.0,    # no cloud: road footprint = trajectory buffered by this (m) on each side
    "density_bin_m": 10.0, "density_metric": "count",   # density style: street length per colour step (m); count | length | area
    "bar_bin_m": 50.0, "tick_chain_m": 50.0,   # single picture: bar chart bin and chainage ruler step (m)
    "sym_alpha": 0.9,         # single picture: symbols are blended with this alpha, overlapping symbols stay visible
    "alligator_min_px": 8,    # single picture: smallest alligator symbol (px)
    "hill_strength": 3.0, "hill_az": 315, "hill_alt": 45,   # lidar-height: hillshade
    "main_halfwidth": 8.0,    # --main-road: road shape only within this distance (m) of the trajectory polyline
    "main_open_m": 0.5,       # --main-road: morphological open radius (m): removes thin spurs
    "main_tol_m": 0.5,        # a damage centre this close (m) to the main road shape still counts as on the main road
    "dot_px": 4,              # density style: dot radius (px)
    "comp_width": 1400, "comp_cols": 2,   # comparison sheet: width of each style picture (px) and columns
    "font_tick": 0.45, "font_title": 0.7, "font_num_ov": 0.6, "font_num_tile": 0.7, "font_legend": 0.55,
}}

# colours (BGR). Detail tiles use the colours of `clean` (_CLN_COLOR); the overview uses the colours of the old region map.
_MAP_GROUPS = ["linear", "alligator", "pothole", "manhole"]
_MAP_OV_COLOR = {"linear": (0, 0, 255), "alligator": (255, 0, 255), "pothole": (0, 140, 255), "manhole": (255, 255, 0)}
_MAP_TRAJ_COLOR = (200, 200, 90)
_MAP_STYLES = ["lidar-intensity", "lidar-height", "schematic-light", "schematic-dark", "density"]
_MAP_PAL_LIGHT = {"linear": (0, 0, 220), "alligator": (190, 0, 190), "pothole": (0, 110, 240), "manhole": (200, 150, 0)}
# per style: panel / text colours of the frame, paper + road + edge of the schematic styles, symbol colours (pal: overview and
# single picture, tilepal: detail tiles), `under` = halo under symbols and text, bar = density bar colour, traj = van path
_MAP_THEME = {
    "lidar-intensity": dict(panel=(30, 30, 30), fg=(255, 255, 255), pal=_MAP_OV_COLOR, tilepal=_CLN_COLOR, under=(0, 0, 0),
                            bar=(0, 160, 255), traj=_MAP_TRAJ_COLOR),
    "lidar-height": dict(panel=(30, 30, 30), fg=(255, 255, 255), pal=_MAP_OV_COLOR, tilepal=_CLN_COLOR, under=(0, 0, 0),
                         bar=(0, 160, 255), traj=(255, 255, 255)),
    "schematic-light": dict(panel=(255, 255, 255), fg=(40, 40, 40), paper=(247, 247, 245), road=(214, 214, 211),
                            edge=(150, 150, 148), pal=_MAP_PAL_LIGHT, tilepal=_MAP_PAL_LIGHT, under=(255, 255, 255),
                            bar=(120, 120, 120), traj=(150, 150, 150)),
    "schematic-dark": dict(panel=(24, 24, 24), fg=(235, 235, 235), paper=(14, 14, 14), road=(52, 52, 52), edge=(105, 105, 105),
                           pal=_MAP_OV_COLOR, tilepal=_MAP_OV_COLOR, under=(0, 0, 0), bar=(0, 160, 255), traj=(110, 110, 110)),
    "density": dict(panel=(255, 255, 255), fg=(40, 40, 40), paper=(247, 247, 245), road=(225, 225, 222), edge=(150, 150, 148),
                    pal=_MAP_PAL_LIGHT, tilepal=_MAP_PAL_LIGHT, under=(255, 255, 255), bar=(120, 120, 120), traj=(150, 150, 150)),
}
_MAP_3D_COLS = ["num", "group", "x", "y", "z", "length_m", "area_m2", "score", "n_panos", "z_dist_m", "in_main_road"]


def _map_cfg(key):
    for k, v in CFG_ADD_MAP["map"].items():
        CFG.setdefault("map", {}).setdefault(k, v)
    return CFG["map"][key]


# ---------------------------------------------------------------- reading the damages
def _map_num(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return str(v)


def _map_float(v, default=float("nan")):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _map_make_damage(num, group, ring, length, area, score, n_panos, extra=None):
    """one damage = a dict with its footprint ring (N,2) and centre (centroid of the footprint)."""
    ring = np.asarray(ring, float)[:, :2]
    if len(ring) > 1 and np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]                                  # no repeated closing vertex
    m0 = ring.mean(axis=0)                                # work relative to the mean: big UTM numbers lose precision
    x, y = ring[:, 0] - m0[0], ring[:, 1] - m0[1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    a2 = cr.sum()
    if abs(a2) > 1e-9:                                    # polygon centroid
        cx, cy = ((x + x2) * cr).sum() / (3 * a2), ((y + y2) * cr).sum() / (3 * a2)
    else:
        cx, cy = 0.0, 0.0
    return dict(num=num, group=group, ring=ring, cx=float(cx + m0[0]), cy=float(cy + m0[1]), length=length, area=area, score=score,
                n_panos=n_panos, bbox=(float(ring[:, 0].min()), float(ring[:, 1].min()), float(ring[:, 0].max()),
                                       float(ring[:, 1].max())),
                extra=extra or {})


def _map_read_damages(path):
    """damages_clean.geojson (footprints) or damages_clean.csv (no footprint: a small square of the same area).
    `path` may also be the clean folder. Returns (damages, n_in_file, skipped Counter)."""
    if os.path.isdir(path):
        gj = os.path.join(path, "damages_clean.geojson")
        path = gj if os.path.exists(gj) else os.path.join(path, "damages_clean.csv")
    if not os.path.exists(path):
        sys.exit(f"damages file not found: {path}")
    out, skipped = [], Counter()
    if path.lower().endswith(".csv"):
        rows = read_csv(path)
        for r in rows:
            g = (r.get("group") or "").strip()
            x, y = _map_float(r.get("x")), _map_float(r.get("y"))
            if g not in _MAP_GROUPS:
                skipped[f"unknown group '{g}'"] += 1
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                skipped["no x / y"] += 1
                continue
            area = _map_float(r.get("area_m2"), 0.0)
            s = max(math.sqrt(area) if area > 0 else 0.0, 0.3) / 2          # half side of the stand-in square
            ring = [(x - s, y - s), (x + s, y - s), (x + s, y + s), (x - s, y + s)]
            out.append(_map_make_damage(_map_num(r.get("num")), g, ring, _map_float(r.get("length_m")), area,
                                        _map_float(r.get("score")), r.get("n_panos", ""), {}))
        return out, len(rows), skipped
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        fc = json.load(f)
    feats = fc.get("features", []) if isinstance(fc, dict) else []
    for ft in feats:
        pr = ft.get("properties") or {}
        g = (pr.get("group") or "").strip() if isinstance(pr.get("group"), str) else ""
        geom = ft.get("geometry") or {}
        coords = geom.get("coordinates")
        try:
            if geom.get("type") == "Polygon":
                ring = np.asarray(coords[0], float)
            elif geom.get("type") == "MultiPolygon":
                ring = np.asarray(coords[0][0], float)           # first part only
            else:
                raise ValueError("geometry is not a polygon")
            if ring.ndim != 2 or len(ring) < 3 or not np.isfinite(ring[:, :2]).all():
                raise ValueError("fewer than 3 finite vertices")
        except (ValueError, TypeError, IndexError, KeyError):
            skipped["no usable footprint"] += 1
            continue
        if g not in _MAP_GROUPS:
            skipped[f"unknown group '{g}'"] += 1
            continue
        extra = {k: pr[k] for k in ("dip_status", "dip_res_cm", "dip_site") if k in pr}
        out.append(_map_make_damage(_map_num(pr.get("num")), g, ring, _map_float(pr.get("length_m")),
                                    _map_float(pr.get("area_m2")), _map_float(pr.get("score")), pr.get("n_panos", ""),
                                    extra))
    return out, len(feats), skipped


# ---------------------------------------------------------------- planning: overview strips and detail tiles
def _map_plan_strips(pts, strip_m, cell, margin, max_px):
    """pts = (N,2) damages + trajectory. Strips along the longer direction, split until no image is bigger than max_px.
    Returns (list of rect dicts x0, ytop, w, h, cell, n_anchors) and the strip length actually used."""
    ex = pts.max(axis=0) - pts.min(axis=0)
    ax = 0 if ex[0] >= ex[1] else 1                      # 0 = street runs along x, 1 = along y
    strip_m = min(strip_m, max_px * cell * 0.9)
    while True:
        a = pts[:, ax]
        lo, hi = a.min() - margin, a.max() + margin
        n = max(1, int(math.ceil((hi - lo) / strip_m)))
        strips = []
        for k in range(n):
            s0, s1 = lo + k * strip_m, min(hi, lo + (k + 1) * strip_m)
            core = (a >= s0) & (a <= s1)
            if not core.any():
                continue                                  # a gap in the street: no image
            near = (a >= s0 - margin) & (a <= s1 + margin)
            p = pts[near, 1 - ax]
            q0, q1 = p.min() - margin, p.max() + margin
            xmin, xmax = (s0, s1) if ax == 0 else (q0, q1)
            ymin, ymax = (q0, q1) if ax == 0 else (s0, s1)
            strips.append(dict(x0=xmin, ytop=ymax, w=int(math.ceil((xmax - xmin) / cell)),
                               h=int(math.ceil((ymax - ymin) / cell)), cell=cell))
        if all(max(s["w"], s["h"]) <= max_px for s in strips) or strip_m <= 20:
            return strips, strip_m
        strip_m /= 2


def _map_name(name, style):
    """file name of a picture; the default style keeps the original name, the others get _<style> before .png"""
    if style == "lidar-intensity":
        return name
    base, ext = os.path.splitext(name)
    return f"{base}_{style}{ext}"


def _map_plan_single(anchors, geo, cell, margin, width_px, max_px):
    """The whole street in ONE raster in the street frame (u along, v across). The pixel is made coarser when the street
    is longer than width_px x cell: never split. Returns a job dict (x0 = u of the left edge, ytop = v of the top edge)."""
    uv = _map_to_frame(geo, anchors)
    u0, u1 = uv[:, 0].min() - margin, uv[:, 0].max() + margin
    v0, v1 = uv[:, 1].min() - margin, uv[:, 1].max() + margin
    c_u, c_v = (u1 - u0) / width_px * 1.0001, (v1 - v0) / max_px * 1.0001
    cs = max(cell, c_u, c_v)
    j = dict(x0=float(u0), ytop=float(v1), w=int(math.ceil((u1 - u0) / cs)), h=int(math.ceil((v1 - v0) / cs)), cell=float(cs), rot=geo)
    corners = _map_from_frame(geo, [(u0, v0), (u0, v1), (u1, v0), (u1, v1)])
    j["wrect"] = (corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max())
    return j


def _map_plan_tiles(damages, tile_m, cell):
    """tiles on a grid of tile_m (corners are multiples of tile_m); only tiles whose CENTRE falls in them.
    Returns a sorted list of job dicts with the numbers of the damages inside."""
    n = max(8, int(round(tile_m / cell)))
    grid = {}
    for i, d in enumerate(damages):
        if d.get("faded"):
            continue                                      # drawn faded only, never a reason for a tile
        grid.setdefault((int(math.floor(d["cx"] / tile_m)), int(math.floor(d["cy"] / tile_m))), []).append(i)
    tiles = []
    for k, ((tx, ty), idx) in enumerate(sorted(grid.items()), 1):
        xmin, ymin = tx * tile_m, ty * tile_m
        tiles.append(dict(kind="tile", x0=xmin, ytop=ymin + tile_m, w=n, h=n, cell=tile_m / n, xmin=xmin, ymin=ymin,
                          xmax=xmin + tile_m, ymax=ymin + tile_m, inside=idx,
                          name=f"tile_{k:03d}_{xmin:.0f}_{ymin:.0f}.png"))
    return tiles


# ---------------------------------------------------------------- cloud: one pass over the files for a batch of rasters
class _MapSample:
    """Uniform random sample of cloud points (x, y, z, intensity) with at most `max_points` kept at the end.
    When the buffer gets twice too big it is thinned to half and the keep probability is halved too."""

    def __init__(self, max_points, seed=1):
        self.max, self.p, self.n, self.parts = int(max_points), 1.0, 0, []
        self.rng = np.random.default_rng(seed)

    def add(self, x, y, z, iv):
        if self.p < 1.0:
            k = self.rng.random(len(x)) < self.p
            x, y, z, iv = x[k], y[k], z[k], iv[k]
        self.parts.append(np.c_[x, y, z, iv])
        self.n += len(x)
        while self.n > 2 * self.max:
            a = np.concatenate(self.parts)
            a = a[self.rng.random(len(a)) < 0.5]
            self.parts, self.n, self.p = [a], len(a), self.p * 0.5

    def result(self):
        a = np.concatenate(self.parts) if self.parts else np.zeros((0, 4))
        if len(a) > self.max:
            a = a[self.rng.choice(len(a), self.max, replace=False)]
        return a


def _map_accumulate(j, x, y, z, iv, zref):
    """add the points to the raster of job j: sum of intensity, sum of (z - zref), number of points per cell."""
    w, h, cell = j["w"], j["h"], j["cell"]
    if j.get("rot"):                                      # single picture: points into the street frame (u, v)
        uv = _map_to_frame(j["rot"], np.c_[x, y])
        x, y = uv[:, 0], uv[:, 1]
    ok = (x >= j["x0"]) & (x < j["x0"] + w * cell) & (y <= j["ytop"]) & (y > j["ytop"] - h * cell)
    if not ok.any():
        return
    col = np.floor((x[ok] - j["x0"]) / cell).astype(np.int64)
    row = np.floor((j["ytop"] - y[ok]) / cell).astype(np.int64)
    good = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    idx = (row * w + col)[good]
    iv, z = iv[ok][good], z[ok][good] - zref
    if len(idx) * 4 < w * h:                              # few points: only touch the cells that are hit
        u, inv = np.unique(idx, return_inverse=True)
        j["n"].flat[u] += np.bincount(inv).astype(np.int32)
        j["sI"].flat[u] += np.bincount(inv, weights=iv).astype(np.float32)
        j["sZ"].flat[u] += np.bincount(inv, weights=z).astype(np.float32)
    else:
        j["n"] += np.bincount(idx, minlength=w * h).reshape(h, w).astype(np.int32)
        j["sI"] += np.bincount(idx, weights=iv, minlength=w * h).reshape(h, w).astype(np.float32)
        j["sZ"] += np.bincount(idx, weights=z, minlength=w * h).reshape(h, w).astype(np.float32)


def _map_alloc(jobs):
    """empty sum / count arrays for the rasters of a batch"""
    for j in jobs:
        j["n"] = np.zeros((j["h"], j["w"]), np.int32)
        j["sI"] = np.zeros((j["h"], j["w"]), np.float32)
        j["sZ"] = np.zeros((j["h"], j["w"]), np.float32)


def _map_pass(files, jobs, corr_tree, corridor, sample, st, rects):
    """Stream every file once. jobs: rasters to fill (strips use only corridor points, tiles use all points).
    sample: _MapSample or None. st: dict with counters (points_read, points_kept, files_skipped, files_failed, ...)."""
    import traceback
    import laspy
    _map_alloc(jobs)
    need_corr = sample is not None or any(j["kind"] in ("strip", "single", "fp") for j in jobs)
    for fn in files:
        name = os.path.basename(fn)
        try:
            with laspy.open(fn) as f:
                mn, mx = f.header.mins, f.header.maxs
                if not any(mx[0] >= r[0] and mn[0] <= r[2] and mx[1] >= r[1] and mn[1] <= r[3] for r in rects):
                    st["files_skipped"].add(name)           # file box does not touch the corridor / tiles: not read
                    continue
                has_int = "intensity" in f.header.point_format.dimension_names
                st["has_int"][name] = has_int
                for pts in f.chunk_iterator(_map_cfg("chunk")):
                    x, y, z = np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)
                    iv = np.asarray(pts.intensity, float) if has_int else np.zeros(len(x))
                    st["points_read"] += len(x)
                    if st["zref"] is None and len(z):
                        st["zref"] = float(z[0])
                    if need_corr:
                        d, _ = corr_tree.query(np.c_[x, y], distance_upper_bound=corridor)
                        c = np.isfinite(d)
                        xc, yc, zc, ic = x[c], y[c], z[c], iv[c]
                        st["points_kept"] += int(c.sum())
                        if sample is not None and len(xc):
                            sample.add(xc, yc, zc, ic)
                    for j in jobs:
                        if j["kind"] in ("strip", "single", "fp"):
                            _map_accumulate(j, xc, yc, zc, ic, st["zref"])
                        else:
                            _map_accumulate(j, x, y, z, iv, st["zref"])
        except Exception:                                  # unreadable / truncated file: say it loudly, go on
            st["files_failed"][name] = traceback.format_exc()
            log(f"  [WARNING] {name}: could not be read completely, what was read of it may be partial:\n"
                + st["files_failed"][name])


def _map_pack_batches(jobs, budget_px):
    """jobs in order -> list of batches; each batch has at most budget_px pixels (a bigger job gets a batch alone)."""
    batches, cur, used = [], [], 0
    for j in jobs:
        px = j["w"] * j["h"]
        if cur and used + px > budget_px:
            batches.append(cur)
            cur, used = [], 0
        cur.append(j)
        used += px
    if cur:
        batches.append(cur)
    return batches


# ---------------------------------------------------------------- styles: colour tables, themes
def _map_lut(anchors_rgb):
    """256 x 3 BGR colour table interpolated between a few RGB anchor colours"""
    a = np.asarray(anchors_rgb, float)
    t = np.linspace(0, 1, len(a))
    tt = np.linspace(0, 1, 256)
    rgb = np.stack([np.interp(tt, t, a[:, k]) for k in range(3)], axis=1)
    return rgb[:, ::-1].round().astype(np.uint8)


def _map_height_lut():
    """perceptual dark-purple -> blue -> green -> yellow table (own small table, viridis-like)"""
    return _map_lut([(68, 1, 84), (71, 44, 122), (59, 81, 139), (44, 113, 142), (33, 144, 141), (39, 173, 129),
                     (92, 200, 99), (170, 220, 50), (253, 231, 37)])


def _map_density_lut():
    """pale yellow -> green -> blue -> navy (more damages = darker)"""
    return _map_lut([(255, 255, 217), (199, 233, 180), (127, 205, 187), (65, 182, 196), (29, 145, 192), (34, 94, 168),
                     (37, 52, 148), (8, 29, 88)])


def _map_theme(style):
    return _MAP_THEME[style]


# ---------------------------------------------------------------- raster -> background image
def _map_grey(j, mode, lo, hi, zref):
    """BGR background image of a raster: dark where no point, grey (45..235) by intensity or height where there are."""
    dark, gmin, gmax = _map_cfg("dark"), _map_cfg("grey_min"), _map_cfg("grey_max")
    out = np.full((j["h"], j["w"], 3), dark, np.uint8)
    has = j["n"] > 0
    if mode == "none" or not has.any():
        return out
    cnt = np.maximum(j["n"], 1)
    if mode == "intensity":
        v = j["sI"] / cnt
        a, b = lo, hi
    else:
        v = j["sZ"] / cnt + zref
        a, b = np.percentile(v[has], [_map_cfg("pct_lo"), _map_cfg("pct_hi")])
    t = np.clip((v - a) / max(float(b - a), 1e-9), 0, 1)
    g = (gmin + t * (gmax - gmin)).astype(np.uint8)
    out[has] = g[has][:, None]
    return out


def _map_hillshade(zrel, has, cell):
    """soft hillshade (light from the upper left of the image) of the mean-height raster; 0.707 = flat"""
    alt, az = math.radians(_map_cfg("hill_alt")), math.radians(_map_cfg("hill_az"))
    k = (5, 5)
    wgt = cv2.blur(has.astype(np.float32), k)
    zz = cv2.blur(np.where(has, zrel, 0).astype(np.float32), k)
    ok = wgt > 0.05
    zf = np.where(ok, zz / np.maximum(wgt, 1e-6), 0).astype(np.float32)   # holes filled from the neighbours
    gy, gx = np.gradient(zf, cell)                         # gy: per metre DOWN the image
    nx, ny, nz = -gx, gy, np.ones_like(gx)                 # normal (east, north, up)
    lx, ly, lz = math.cos(alt) * math.sin(az), math.cos(alt) * math.cos(az), math.sin(alt)
    shade = (nx * lx + ny * ly + nz * lz) / np.sqrt(nx * nx + ny * ny + 1)
    return np.where(ok, shade, math.sin(alt)), math.sin(alt)


def _map_height_colour(j, zref):
    """height relief: perceptual colour table + soft hillshade (so kerbs show); dark where no point"""
    out = np.full((j["h"], j["w"], 3), _map_cfg("dark"), np.uint8)
    has = j["n"] > 0
    if not has.any():
        return out
    zrel = j["sZ"] / np.maximum(j["n"], 1)                 # relative to zref
    a, b = np.percentile(zrel[has], [_map_cfg("pct_lo"), _map_cfg("pct_hi")])
    t = np.clip((zrel - a) / max(float(b - a), 1e-6), 0, 1)
    col = _map_height_lut()[(t * 255).astype(np.uint8)].astype(np.float32)
    shade, flat = _map_hillshade(zrel, has, j["cell"])
    f = np.clip(1 + _map_cfg("hill_strength") * (shade - flat), 0.35, 1.6)
    out[has] = np.clip(col[has] * f[has][:, None], 0, 255).astype(np.uint8)
    return out


def _map_footprint_counts(n, cell, fcell, min_pts, close_m, speck_m):
    """Road footprint from the point counts: a cell of fcell m is occupied if it holds >= min_pts points; small holes are
    closed, small specks removed. Works at the raster's own pixel size. Returns a bool mask (h, w)."""
    h, w = n.shape
    if cell < fcell:                                       # count the points per footprint cell
        fw, fh = max(1, int(round(w * cell / fcell))), max(1, int(round(h * cell / fcell)))
        cnt = cv2.resize(n.astype(np.float32), (fw, fh), interpolation=cv2.INTER_AREA) * ((fcell / cell) ** 2)
        fc = fcell
    else:                                                  # coarser raster: points per footprint-sized area
        fw, fh, fc = w, h, cell
        cnt = n.astype(np.float32) * ((fcell / cell) ** 2)
    occ = (cnt >= min_pts).astype(np.uint8)
    kc = max(1, int(round(close_m / fc)))
    if kc > 1:
        occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    ks = max(1, int(round(speck_m / fc)))
    if ks > 1:
        occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    if (fw, fh) != (w, h):
        occ = cv2.resize(occ, (w, h), interpolation=cv2.INTER_NEAREST)
    return occ.astype(bool)


_MAP_NUMBERS = [True]   # --no-numbers: the single picture and the overview strips carry no #number
_MAP_GAP_M = 15.0   # consecutive trajectory positions farther apart than this (m) = a gap without images


def _map_footprint_traj(shape, tj, x0, ytop, ppm, halfwidth):
    """Road footprint without a cloud: the trajectory drawn as a band of width 2 x halfwidth (flat caps + round joints)."""
    m = np.zeros(shape, np.uint8)
    if tj is None or len(tj) < 1:
        return m.astype(bool)
    th = max(1, int(round(2 * halfwidth * ppm)))
    p = np.round(_map_px(tj, x0, ytop, ppm)).astype(np.int64)
    h, w = shape
    near = (p[:, 0] > -th) & (p[:, 0] < w + th) & (p[:, 1] > -th) & (p[:, 1] < h + th)
    for i in np.nonzero(near)[0]:
        cv2.circle(m, (int(p[i, 0]), int(p[i, 1])), th // 2, 1, -1)
    step = np.hypot(*np.diff(np.asarray(tj, float)[:, :2], axis=0).T) if len(tj) > 1 else np.zeros(0)
    for i in np.nonzero(near[:-1] | near[1:])[0]:
        if step[i] > _MAP_GAP_M:                           # trajectory jump (no images): the road is not joined across it
            continue
        cv2.line(m, (int(p[i, 0]), int(p[i, 1])), (int(p[i + 1, 0]), int(p[i + 1, 1])), 1, th)
    return m.astype(bool)


def _map_u_field(j, geo):
    """distance along the street axis (m, 0 = start of the street) of every pixel centre; shape (1, w) or (h, w)"""
    w, h, cell = j["w"], j["h"], j["cell"]
    if j.get("rot"):                                       # rotated picture: u is simply the column
        return (j["x0"] + (np.arange(w) + 0.5) * cell - geo["u_start"])[None, :]
    xs = j["x0"] + (np.arange(w) + 0.5) * cell
    ys = j["ytop"] - (np.arange(h) + 0.5) * cell
    return ((xs - geo["xo"]) * geo["c"])[None, :] + ((ys - geo["yo"]) * geo["s"])[:, None] - geo["u_start"]


def _map_main_filter(mask, tj, x0, ytop, ppm, hw, open_m, close_m, cell):
    """Main road only. (a) keep the footprint within hw metres of the trajectory polyline (distance to the segments),
    (b) keep only the connected parts that touch the van path (no islands, no side streets), (c) open (thin spurs go),
    then close small holes. Returns (mask, [m2 removed by a, b, c])."""
    band = _map_footprint_traj(mask.shape, tj, x0, ytop, ppm, hw)
    m1 = mask & band
    line = _map_footprint_traj(mask.shape, tj, x0, ytop, ppm, 0.0)      # the van path itself, 1 px wide
    n_lab, lab = cv2.connectedComponents(m1.astype(np.uint8), connectivity=8)
    keep = np.unique(lab[line & m1])
    m2 = np.isin(lab, keep[keep > 0]) if n_lab > 1 else m1
    m3 = m2.astype(np.uint8)
    ko = max(1, int(round(2 * open_m * ppm)))
    if ko > 1:
        m3 = cv2.morphologyEx(m3, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
    kc = max(1, int(round(close_m * ppm)))
    if kc > 1:
        m3 = cv2.morphologyEx(m3, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    m3 = m3.astype(bool) & band
    a2 = cell * cell
    return m3, [float((mask.sum() - m1.sum()) * a2), float((m1.sum() - m2.sum()) * a2), float((m2.sum() - m3.sum()) * a2)]


def _map_raw_footprint(j, ctx):
    if ctx["src"] == "cloud":
        return _map_footprint_counts(j["n"], j["cell"], _map_cfg("footprint_cell"), _map_cfg("footprint_min_pts"),
                                     _map_cfg("footprint_close_m"), _map_cfg("footprint_speck_m"))
    if ctx["src"] == "trajectory":
        return _map_footprint_traj((j["h"], j["w"]), ctx["traj"], j["x0"], j["ytop"], 1.0 / j["cell"], ctx["halfwidth"])
    return np.zeros((j["h"], j["w"]), bool)


def _map_job_mask(j, ctx):
    """road footprint of a raster (bool); restricted to the main road when --main-road is on. Cached in j['mask']."""
    if j.get("mask") is None:
        m = _map_raw_footprint(j, ctx)
        mn = ctx["main"]
        if mn["on"] and ctx["traj"] is not None:
            m, _ = _map_main_filter(m, ctx["traj"], j["x0"], j["ytop"], 1.0 / j["cell"], mn["hw"], mn["open_m"],
                                    _map_cfg("footprint_close_m"), j["cell"])
        j["mask"] = m
    return j["mask"]


def _map_membership(fpj, src, traj_xy, geo, dmg, road_hw, main_hw, open_m):
    """Is the centre of every damage on the main road? Uses the raster `fpj` (0.25 m cells, street frame).
    Returns (list of True / False, stats dict). If the main road shape comes out empty: list of None (no decision)."""
    tj = _map_to_frame(geo, traj_xy)
    ctx = dict(src=src, traj=tj, halfwidth=road_hw)
    raw = _map_raw_footprint(fpj, ctx)
    mask, rem = _map_main_filter(raw, tj, fpj["x0"], fpj["ytop"], 1.0 / fpj["cell"], main_hw, open_m,
                                 _map_cfg("footprint_close_m"), fpj["cell"])
    a2 = fpj["cell"] ** 2
    stats = dict(raw=float(raw.sum() * a2), a=rem[0], b=rem[1], c=rem[2], final=float(mask.sum() * a2))
    for key in ("n", "sI", "sZ"):
        fpj[key] = None
    if not mask.any():
        return [None] * len(dmg), stats
    tol = max(1, int(round(_map_cfg("main_tol_m") / fpj["cell"])))
    if tol > 1:
        mask = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tol, tol))).astype(bool)
    uv = _map_to_frame(geo, np.array([(d["cx"], d["cy"]) for d in dmg]))
    col = np.floor((uv[:, 0] - fpj["x0"]) / fpj["cell"]).astype(np.int64)
    row = np.floor((fpj["ytop"] - uv[:, 1]) / fpj["cell"]).astype(np.int64)
    ok = (col >= 0) & (col < fpj["w"]) & (row >= 0) & (row < fpj["h"])
    res = [bool(ok[i] and mask[row[i], col[i]]) for i in range(len(dmg))]
    return res, stats


def _map_style_base(j, style, ctx):
    """Background image of a raster in a style. ctx: mode, lo, hi, zref, src (footprint source), traj (frame xy), geo, dens."""
    th = _map_theme(style)
    if style in ("lidar-intensity", "lidar-height"):
        img = _map_grey(j, ctx["mode"], ctx["lo"], ctx["hi"], ctx["zref"]) if style == "lidar-intensity" \
            else _map_height_colour(j, ctx["zref"])
        if ctx["main"]["on"]:                              # main road only: nothing of the LiDAR outside its shape
            img[~_map_job_mask(j, ctx)] = _map_cfg("dark")
        return img
    # schematic-light / schematic-dark / density: a flat road footprint, no LiDAR colour
    mask = _map_job_mask(j, ctx)
    img = np.empty((j["h"], j["w"], 3), np.uint8)
    img[:] = th["paper"]
    if style == "density" and mask.any():
        vals = ctx["dens"]["vals"]
        vmax = max(float(vals.max()), 1e-9)
        lut = _map_density_lut()
        table = np.empty((len(vals), 3), np.uint8)
        for i, v in enumerate(vals):
            table[i] = th["road"] if v <= 0 else lut[int(round(255 * min(v / vmax, 1.0)))]
        uf = _map_u_field(j, ctx["geo"])
        idx = np.clip(np.floor(uf / ctx["dens"]["bin_m"]).astype(np.int64), 0, len(vals) - 1)
        img[mask] = table[np.broadcast_to(idx, mask.shape)[mask]]
    else:
        img[mask] = th["road"]
    if mask.any():
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, th["edge"], 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- drawing helpers
def _map_text(img, s, org, scale, col=(255, 255, 255), thick=1, outline=3, ocol=(0, 0, 0)):
    """text with an outline (readable on any background)"""
    if outline:
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, ocol, thick + outline, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def _map_px(xy, x0, ytop, ppm):
    """frame (x, y) -> image pixel (float), the frame's y axis points up"""
    xy = np.asarray(xy, float)
    return np.c_[(xy[:, 0] - x0) * ppm, (ytop - xy[:, 1]) * ppm]


def _map_draw_traj(img, traj_xy, x0, ytop, ppm, width_m, height_m, col, thick=1):
    """van path as a thin line; only the segments near the image are drawn"""
    if traj_xy is None or len(traj_xy) < 2:
        return
    pad = 30.0
    xmin, xmax, ymax, ymin = x0 - pad, x0 + width_m + pad, ytop + pad, ytop - height_m - pad
    inside = (traj_xy[:, 0] >= xmin) & (traj_xy[:, 0] <= xmax) & (traj_xy[:, 1] >= ymin) & (traj_xy[:, 1] <= ymax)
    seg = np.nonzero(inside[:-1] | inside[1:])[0]
    if not len(seg):
        return
    p = np.round(_map_px(traj_xy, x0, ytop, ppm)).astype(np.int64)
    step = np.hypot(*np.diff(np.asarray(traj_xy, float)[:, :2], axis=0).T)
    for i in seg:
        if step[i] > _MAP_GAP_M:                           # a jump in the trajectory = no images there: no line across it
            continue
        cv2.line(img, (int(p[i, 0]), int(p[i, 1])), (int(p[i + 1, 0]), int(p[i + 1, 1])), col, thick, cv2.LINE_AA)


def _map_nice_length(max_m):
    """largest 1-2-5 length (m) that is not longer than max_m"""
    best = 0.1
    for e in (0.1, 1, 10, 100, 1000):
        for m in (1, 2, 5):
            if m * e <= max_m:
                best = m * e
    return best


def _map_legend(img, items, x, y, scale, th, box=14):
    """legend: colour square + text per line (colour None = text only)"""
    lh = int(box * 1.6)
    tk = max(int(round(scale * 2)), 1)
    for i, (name, col) in enumerate(items):
        yy = y + 8 + i * lh
        if col is not None:
            cv2.rectangle(img, (x + 8, yy), (x + 8 + box, yy + box), col, -1)
            cv2.rectangle(img, (x + 8, yy), (x + 8 + box, yy + box), th["fg"], 1)
        cv2.putText(img, name, (x + 16 + box, yy + box - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, th["fg"], tk, cv2.LINE_AA)


def _map_compose(raster, x0, ytop, ppm, tick_m, title, legend_items, legend_scale, n_text=None, style="lidar-intensity",
                 single=None, cbar=None):
    """Frame around a raster: header (title + legend + north arrow), scale bar and
      * normal pictures: coordinate ticks (EPSG:25832 metres) on x and y;
      * single picture (`single` dict): damages per bar bin under the picture and a chainage ruler (distance along the
        street axis), the north arrow turned to the real north.
    `cbar` = (label, vmin, vmax, lut) draws a colour scale in the header (density style).
    Returns (canvas, offset_x, offset_y): the raster starts at pixel (offset_x, offset_y) of the canvas."""
    th = _map_theme(style)
    fg, panel = th["fg"], th["panel"]
    h, w = raster.shape[:2]
    left, right = 95, 30
    lh = int(14 * 1.6)
    head = 62 + lh * len(legend_items) + 16
    bars = single is not None and single.get("bars") is not None
    bars_h = 96 if bars else 0
    bottom = 55 + bars_h
    cw = max(left + w + right, 900)
    canvas = np.empty((head + h + bottom, cw, 3), np.uint8)
    canvas[:] = panel
    canvas[head:head + h, left:left + w] = raster
    ft = _map_cfg("font_tick")
    _map_text(canvas, title, (10, 30), _map_cfg("font_title"), fg, outline=0)
    if n_text:
        _map_text(canvas, n_text, (10, 52), ft + 0.1, fg, outline=0)
    _map_legend(canvas, legend_items, 10, 62, legend_scale, th)
    # north arrow (top right); in a rotated picture it points to the real north
    dx, dy = single["north"] if single else (0.0, -1.0)
    cx_, cy_ = cw - 45, 88
    tail, tip = (int(cx_ - 30 * dx), int(cy_ - 30 * dy)), (int(cx_ + 30 * dx), int(cy_ + 30 * dy))
    cv2.arrowedLine(canvas, tail, tip, fg, 2, cv2.LINE_AA, tipLength=0.3)
    _map_text(canvas, "N", (int(cx_ + 46 * dx) - 8, int(cy_ + 46 * dy) + 7), 0.7, fg, outline=0)
    if cbar:                                               # colour scale (density style)
        lab, vmin, vmax, lut = cbar
        bx, by, bw = 560, 88, 300
        for i in range(bw):
            canvas[by:by + 16, bx + i] = lut[int(255 * i / (bw - 1))]
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + 16), fg, 1)
        _map_text(canvas, f"{vmin:g}", (bx, by + 34), ft, fg, outline=0)
        _map_text(canvas, f"{vmax:g}", (bx + bw - 30, by + 34), ft, fg, outline=0)
        _map_text(canvas, lab, (bx, by - 8), ft + 0.05, fg, outline=0)
    cv2.rectangle(canvas, (left - 1, head - 1), (left + w, head + h), fg, 1)
    x1, y0 = x0 + w / ppm, ytop - h / ppm
    if single is None:                                     # ticks: x along the bottom, y along the left side
        for xv in np.arange(math.ceil(x0 / tick_m) * tick_m, x1, tick_m):
            px = int(round(left + (xv - x0) * ppm))
            cv2.line(canvas, (px, head + h), (px, head + h + 8), fg, 1)
            cv2.line(canvas, (px, head + h - 6), (px, head + h), fg, 1)
            s = f"{xv:.0f}"
            tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, ft, 1)[0][0]
            _map_text(canvas, s, (px - tw // 2, head + h + 24), ft, fg, outline=0)
        for yv in np.arange(math.ceil(y0 / tick_m) * tick_m, ytop, tick_m):
            py = int(round(head + (ytop - yv) * ppm))
            cv2.line(canvas, (left - 8, py), (left, py), fg, 1)
            cv2.line(canvas, (left, py), (left + 6, py), fg, 1)
            s = f"{yv:.0f}"
            tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, ft, 1)[0][0]
            _map_text(canvas, s, (left - 12 - tw, py + 5), ft, fg, outline=0)
        _map_text(canvas, "x (m)  EPSG:25832", (left, head + h + 46), ft, fg, outline=0)
    else:                                                  # chainage ruler + density bars
        ytop_r = head + h + bars_h
        if bars:
            cnt, bbin = single["bars"], single["bar_bin"]
            vmaxb = max(int(max(cnt)), 1)
            base = head + h + bars_h - 6
            full = bars_h - 34
            cv2.line(canvas, (left, base), (left + w, base), fg, 1)
            for k, v in enumerate(cnt):
                xa = int(round(left + (single["u_start"] + k * bbin - x0) * ppm))
                xb = min(left + w, int(round(left + (single["u_start"] + (k + 1) * bbin - x0) * ppm)))
                if v > 0:
                    hh = max(2, int(round(full * v / vmaxb)))
                    cv2.rectangle(canvas, (xa + 1, base - hh), (max(xa + 1, xb - 1), base - 1), th["bar"], -1)
                    if xb - xa >= 22:
                        _map_text(canvas, str(int(v)), (xa + 3, base - hh - 4), 0.4, fg, outline=0)
            _map_text(canvas, "damages", (8, head + h + 36), 0.4, fg, outline=0)
            _map_text(canvas, f"per {bbin:g} m", (8, head + h + 52), 0.4, fg, outline=0)
        step = single["chain_step"]
        for sv in np.arange(0, single["length"] + 1e-6, step):
            px = int(round(left + (single["u_start"] + sv - x0) * ppm))
            cv2.line(canvas, (px, ytop_r), (px, ytop_r + 8), fg, 1)
            cv2.line(canvas, (px, head + h), (px, head + h + 5), fg, 1)
            s = f"{sv:.0f}"
            tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, ft, 1)[0][0]
            _map_text(canvas, s, (px - tw // 2, ytop_r + 24), ft, fg, outline=0)
        _map_text(canvas, "chainage (m) along the street axis, start at the left", (left, ytop_r + 46), ft, fg, outline=0)
    # scale bar inside the raster, bottom right
    L = _map_nice_length(0.2 * w / ppm)
    bpx = int(round(L * ppm))
    bx1, by = left + w - 20, head + h - 22
    bx0 = bx1 - bpx
    cv2.rectangle(canvas, (bx0 - 6, by - 20), (bx1 + 6, by + 10), panel, -1)
    cv2.line(canvas, (bx0, by), (bx1, by), fg, 3)
    cv2.line(canvas, (bx0, by - 5), (bx0, by + 5), fg, 2)
    cv2.line(canvas, (bx1, by - 5), (bx1, by + 5), fg, 2)
    _map_text(canvas, f"{L:g} m", (bx0, by - 8), ft + 0.05, fg, outline=0)
    return canvas, left, head


_MAP_PAPER = {}      # set by damage-map --paper


def _map_legend_overview(damages, has_traj, style="lidar-intensity"):
    """legend lines with counts for the whole street"""
    pal = _map_theme(style)["pal"]
    n_fad = sum(1 for d in damages if d.get("faded"))
    damages = [d for d in damages if not d.get("faded")]
    n = Counter(d["group"] for d in damages)
    lin = sum(d["length"] for d in damages if d["group"] == "linear" and math.isfinite(d["length"]))
    alg = sum(d["area"] for d in damages if d["group"] == "alligator" and math.isfinite(d["area"]))
    dot = style == "density"
    if _MAP_PAPER.get("on"):                               # --paper: full names, one crack class, no symbol notes
        items = [(f"Cracks (alligator, longitudinal, transverse): {n['linear'] + n['alligator']}", pal["linear"]),
                 (f"Potholes: {n['pothole']}", pal["pothole"]),
                 (f"Manholes: {n['manhole']}", pal["manhole"])]
        if n_fad:
            items.append((f"Outside the main road (faded): {n_fad}", (150, 150, 150)))
        if has_traj:
            items.append(("Vehicle trajectory", _map_theme(style)["traj"]))
        return items
    items = [(f"crack ({'dot' if dot else 'red dot'}): {n['linear']}, total length {lin:.1f} m", pal["linear"]),
             (f"alligator ({'dot' if dot else 'footprint'}): {n['alligator']}, total area {alg:.1f} m2", pal["alligator"]),
             (f"manhole ({'dot' if dot else 'ring'}): {n['manhole']}", pal["manhole"]),
             (f"pothole ({'dot' if dot else 'ring'}): {n['pothole']}", pal["pothole"])]
    if n_fad:
        items.append((f"outside the main road (faded): {n_fad}", (150, 150, 150)))
    if has_traj:
        items.append(("van path", _map_theme(style)["traj"]))
    return items


def _map_split_faded(img, damages, draw):
    """damages drawn faded (outside the main road, --no-main-damages): draw them on a copy and blend with 35 %.
    Returns the damages that are drawn normally."""
    fad = [dict(d, faded=False) for d in damages if d.get("faded")]
    if not fad:
        return damages
    layer = img.copy()
    draw(layer, fad)
    cv2.addWeighted(layer, 0.35, img, 0.65, 0, img)
    return [d for d in damages if not d.get("faded")]


def _map_draw_overview_symbols(img, damages, x0, ytop, ppm, style="lidar-intensity", alpha=1.0, min_px=0):
    """symbols of FIXED pixel size (visible at any zoom). Drawn on a layer and blended with `alpha`, so overlapping
    symbols all stay visible. Alligators: true footprint (at least min_px pixels wide) with an outline."""
    damages = _map_split_faded(img, damages, lambda im, dm: _map_draw_overview_symbols(im, dm, x0, ytop, ppm, style, 1.0, min_px))
    th = _map_theme(style)
    pal, under = th["pal"], th["under"]
    ring_r = {"manhole": _map_cfg("manhole_ring_px"), "pothole": _map_cfg("pothole_ring_px")}
    tk = _map_cfg("ring_thick_px")
    fn = _map_cfg("font_num_ov")
    layer = img.copy() if alpha < 1.0 else img
    ctr = lambda d: np.round(_map_px([(d["cx"], d["cy"])], x0, ytop, ppm)[0]).astype(int)
    for d in damages:                                     # 1. alligator footprints (filled, outlined)
        if d["group"] != "alligator":
            continue
        pts = np.round(_map_px(d["ring"], x0, ytop, ppm)).astype(np.int32)
        cv2.fillPoly(layer, [pts], pal["alligator"])
        cv2.polylines(layer, [pts], True, under, 1, cv2.LINE_AA)
        if min_px and max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) < min_px:      # tiny footprint: minimum symbol
            c = ctr(d)
            cv2.circle(layer, (int(c[0]), int(c[1])), min_px // 2, pal["alligator"], -1, cv2.LINE_AA)
            cv2.circle(layer, (int(c[0]), int(c[1])), min_px // 2, under, 1, cv2.LINE_AA)
    for d in damages:                                     # 2. cracks: dots, radius grows with the length
        if d["group"] != "linear":
            continue
        c = ctr(d)
        L = d["length"] if math.isfinite(d["length"]) else 0.0
        r = int(min(_map_cfg("crack_max_px"), max(_map_cfg("crack_min_px"), round(_map_cfg("crack_px_per_m") * L))))
        cv2.circle(layer, (int(c[0]), int(c[1])), r + 1, under, -1, cv2.LINE_AA)
        cv2.circle(layer, (int(c[0]), int(c[1])), r, pal["linear"], -1, cv2.LINE_AA)
    for d in damages:                                     # 3. rings
        if d["group"] in ring_r:
            c = ctr(d)
            r = ring_r[d["group"]]
            t = tk + 1 if d["group"] == "pothole" else tk
            cv2.circle(layer, (int(c[0]), int(c[1])), r, under, t + 2, cv2.LINE_AA)
            cv2.circle(layer, (int(c[0]), int(c[1])), r, pal[d["group"]], t, cv2.LINE_AA)
    if layer is not img:
        cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)
    for d in damages:                                     # 4. numbers next to potholes and alligators (--no-numbers: none)
        if _MAP_NUMBERS[0] and d["group"] in ("pothole", "alligator"):
            c = ctr(d)
            off = ring_r.get(d["group"], 10) + 4
            _map_text(img, f"#{d['num']}", (int(c[0]) + off, int(c[1]) - off + 6), fn, pal[d["group"]], 2, 3, under)


def _map_draw_dots(img, damages, x0, ytop, ppm, style):
    """density style: every damage is a small dot with a white edge on top of the coloured road"""
    damages = _map_split_faded(img, damages, lambda im, dm: _map_draw_dots(im, dm, x0, ytop, ppm, style))
    pal = _map_theme(style)["pal"]
    r = _map_cfg("dot_px")
    for d in damages:
        c = np.round(_map_px([(d["cx"], d["cy"])], x0, ytop, ppm)[0]).astype(int)
        cv2.circle(img, (int(c[0]), int(c[1])), r + 1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(c[0]), int(c[1])), r - 1, pal[d["group"]], -1, cv2.LINE_AA)


def _map_draw_tile_symbols(img, damages, x0, ytop, ppm, inside_nums, pal, under):
    """real footprints (dark 3 px outline under the 2 px colour line), semi-transparent fill, #number"""
    damages = _map_split_faded(img, damages, lambda im, dm: _map_draw_tile_symbols(im, dm, x0, ytop, ppm, inside_nums, pal, under))
    cb, cc = _map_cfg("tile_outline_black"), _map_cfg("tile_outline_col")
    polys = [(d, np.round(_map_px(d["ring"], x0, ytop, ppm)).astype(np.int32)) for d in damages]
    over = img.copy()
    for d, p in polys:
        cv2.fillPoly(over, [p], pal[d["group"]])
    cv2.addWeighted(over, _map_cfg("fill_alpha"), img, 1 - _map_cfg("fill_alpha"), 0, img)
    for d, p in polys:
        cv2.polylines(img, [p], True, under, cb, cv2.LINE_AA)
        cv2.polylines(img, [p], True, pal[d["group"]], cc, cv2.LINE_AA)
    hh, ww = img.shape[:2]
    fn = _map_cfg("font_num_tile")
    for d, p in polys:
        if id(d) not in inside_nums:
            continue                                      # centre in the next tile: its number is written there
        s = f"#{d['num']}"
        tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fn, 2)[0][0]
        x = int(p[:, 0].max()) + 6
        if x + tw > ww - 2:
            x = max(2, int(p[:, 0].min()) - tw - 6)
        y = int(np.clip(p[:, 1].min() + 14, 16, hh - 4))
        _map_text(img, s, (x, y), fn, pal[d["group"]], 2, 3, under)


# ---------------------------------------------------------------- the street axis (PCA), chainage, density
def _map_street_geo(anchors, traj_xy, dxy):
    """Principal axis of the trajectory (or of the damages without a trajectory). The street is turned so that this
    axis runs left to right. u = distance along the axis, v = across (left = up in the picture).
    Chainage = u - u_start (a curved street is a little longer than its chainage)."""
    pts = traj_xy if traj_xy is not None and len(traj_xy) >= 2 else dxy
    xo, yo = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    q = pts - [xo, yo]
    ang = 0.0
    if len(q) >= 2 and float(np.abs(q).max()) > 1e-6:
        w_, v_ = np.linalg.eigh(q.T @ q)
        vx, vy = v_[:, int(np.argmax(w_))]
        if vx < -1e-12 or (abs(vx) <= 1e-12 and vy < 0):
            vx, vy = -vx, -vy
        ang = math.atan2(vy, vx)
    geo = dict(xo=xo, yo=yo, c=math.cos(ang), s=math.sin(ang), angle=math.degrees(ang))
    uv = _map_to_frame(geo, anchors)
    u, v = uv[:, 0], uv[:, 1]
    geo["u_start"], geo["length"] = float(u.min()), float(u.max() - u.min())
    geo["start_xy"], geo["end_xy"] = anchors[int(np.argmin(u))].tolist(), anchors[int(np.argmax(u))].tolist()
    geo["v_range"] = (float(v.min()), float(v.max()))
    return geo


def _map_to_frame(geo, xy):
    """world (x, y) -> street frame (u, v); geo None = no rotation"""
    xy = np.asarray(xy, float)
    if geo is None:
        return xy
    dx, dy = xy[:, 0] - geo["xo"], xy[:, 1] - geo["yo"]
    return np.c_[dx * geo["c"] + dy * geo["s"], -dx * geo["s"] + dy * geo["c"]]


def _map_from_frame(geo, uv):
    uv = np.asarray(uv, float)
    return np.c_[geo["xo"] + uv[:, 0] * geo["c"] - uv[:, 1] * geo["s"], geo["yo"] + uv[:, 0] * geo["s"] + uv[:, 1] * geo["c"]]


def _map_bins(damages, geo, bin_m, metric):
    """value per bin of street length along the chainage: count of damages, or damaged length (cracks, m), or damaged
    area (alligators + potholes, m2)"""
    if not damages:
        return np.zeros(1)
    u = _map_to_frame(geo, np.array([(d["cx"], d["cy"]) for d in damages]))[:, 0] - geo["u_start"]
    nb = max(1, int(math.floor(geo["length"] / bin_m)) + 1)
    vals = np.zeros(nb)
    for d, uu in zip(damages, u):
        if d.get("faded"):
            continue                                      # only the damages kept
        k = min(nb - 1, max(0, int(math.floor(uu / bin_m))))
        if metric == "length":
            vals[k] += d["length"] if d["group"] == "linear" and math.isfinite(d["length"]) else 0.0
        elif metric == "area":
            vals[k] += d["area"] if d["group"] in ("alligator", "pothole") and math.isfinite(d["area"]) else 0.0
        else:
            vals[k] += 1
    return vals


def _map_comparison(images, width, cols, path):
    """grid of the style pictures, all scaled to the same width, with the style name written on each"""
    names = list(images)
    tiles = []
    for nm in names:
        im = images[nm]
        hh = max(1, int(round(im.shape[0] * width / im.shape[1])))
        t = cv2.resize(im, (width, hh), interpolation=cv2.INTER_AREA)
        lab = np.zeros((40, width, 3), np.uint8)               # a label strip above the picture
        cv2.putText(lab, nm, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(np.vstack([lab, t]))
    rows = int(math.ceil(len(tiles) / cols))
    cell_h = max(t.shape[0] for t in tiles)
    pad = 12
    sheet = np.full((rows * (cell_h + pad) + pad, cols * (width + pad) + pad, 3), 70, np.uint8)
    for k, t in enumerate(tiles):
        r, c_ = divmod(k, cols)
        y, x = pad + r * (cell_h + pad), pad + c_ * (width + pad)
        sheet[y:y + t.shape[0], x:x + width] = t
    return sheet, imwrite_u(path, sheet)


# ---------------------------------------------------------------- z from the cloud
def _map_z_values(sample_xyz, damages, k, out_dist):
    """z = median z of the k nearest cloud points of the damage centre. Returns (z, dist) arrays (nan when none or
    when the nearest cloud point is farther than out_dist)."""
    from scipy.spatial import cKDTree
    n = len(damages)
    z, dist = np.full(n, np.nan), np.full(n, np.nan)
    if not len(sample_xyz) or not n:
        return z, dist
    tree = cKDTree(sample_xyz[:, :2])
    cen = np.array([(d["cx"], d["cy"]) for d in damages])
    kk = min(k, len(sample_xyz))
    dd, ii = tree.query(cen, k=kk)
    dd, ii = dd.reshape(n, kk), ii.reshape(n, kk)
    for r in range(n):
        dist[r] = dd[r, 0]
        if dd[r, 0] <= out_dist:
            z[r] = float(np.median(sample_xyz[ii[r], 2]))
    return z, dist


def _map_write_3d(out_dir, damages, z, dist):
    """damages_3d.csv, damages_3d.geojson (PolygonZ) and damages_3d_points.geojson (Point Z)"""
    rows = []
    for d, zz, dz in zip(damages, z, dist):
        rows.append(dict(num=d["num"], group=d["group"], x=f"{d['cx']:.3f}", y=f"{d['cy']:.3f}",
                         z="" if not math.isfinite(zz) else f"{zz:.3f}",
                         length_m="" if not math.isfinite(d["length"]) else f"{d['length']:.2f}",
                         area_m2="" if not math.isfinite(d["area"]) else f"{d['area']:.3f}",
                         score="" if not math.isfinite(d["score"]) else f"{d['score']:.3f}", n_panos=d["n_panos"],
                         z_dist_m="" if not math.isfinite(dz) else f"{dz:.2f}",
                         in_main_road="" if d.get("in_main") is None else int(bool(d["in_main"]))))
    write_csv(os.path.join(out_dir, "damages_3d.csv"), rows, _MAP_3D_COLS)
    crs = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::25832"}}
    polys, pts = [], []
    for d, zz in zip(damages, z):
        has_z = math.isfinite(zz)
        pr = {"num": d["num"], "group": d["group"],
              "z": round(float(zz), 3) if has_z else None,
              "length_m": None if not math.isfinite(d["length"]) else round(d["length"], 2),
              "area_m2": None if not math.isfinite(d["area"]) else round(d["area"], 3),
              "score": None if not math.isfinite(d["score"]) else round(d["score"], 3), "n_panos": d["n_panos"],
              "in_main_road": None if d.get("in_main") is None else int(bool(d["in_main"]))}
        pr.update(d["extra"])
        ring = [[float(a), float(b)] + ([float(zz)] if has_z else []) for a, b in d["ring"]]
        ring.append(ring[0])
        polys.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": pr})
        c = [float(d["cx"]), float(d["cy"])] + ([float(zz)] if has_z else [])
        pts.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": c}, "properties": pr})
    for name, feats in (("damages_3d.geojson", polys), ("damages_3d_points.geojson", pts)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "crs": crs, "features": feats}, f)


# ---------------------------------------------------------------- the command
def cmd_damage_map(a):
    """Top-down maps of the clean damages in several styles, ONE picture of the whole street, detail tiles, 3D export.

    Reads:  damages_clean.geojson of `clean` (footprints on the ground, EPSG:25832) or damages_clean.csv, or the clean folder;
            the LiDAR ground cloud (.las/.laz, --cloud / --cloud-dir, ALL points are used) for the background / road shape
            (--background intensity | height | none for lidar-intensity); optional --traj (van path, and the street axis).
    STYLES (--style): lidar-intensity (default; grey LiDAR intensity), lidar-height (relief in a perceptual colour table with
      hillshade so kerbs show), schematic-light (paper, flat light-grey road shape, saturated damages), schematic-dark
      (dark version), density (road shape coloured by damages / crack length / area per 10 m of street, dots on top;
      --density-metric), all (one single picture per style + comparison_styles.png, a grid of all of them).
    ROAD SHAPE of the schematic styles (flat colour only, no LiDAR colour): from the cloud = cells of --footprint-cell m
      (0.25) with at least --footprint-points points, small holes closed, specks removed (it is the whole ground, so a
      pavement next to the road is included); without cloud = the trajectory buffered by --road-halfwidth m (7). The log
      says which one was used.
    MAIN ROAD (--main-road, needs --traj): only the carriageway the van drove on. The road shape is cut to the cells within
      --main-halfwidth m (8) of the trajectory polyline, then only the parts connected to the van path stay (no islands,
      no side streets, no car parks), thin spurs are opened away (0.5 m) and small holes closed. This shape is used by
      every style, the single picture, the strips and the tiles; lidar-intensity / lidar-height show the LiDAR only inside it.
      The log gives the m2 removed by each step. Damages whose centre is outside (0.5 m tolerance) are not drawn, are
      counted in the funnel and the summary and listed in outside_main_road.csv; --no-main-damages draws them faded
      (and says so in the legend). Density and the bar chart use only the damages kept. damages_3d.csv / .geojson always
      carry in_main_road (1 / 0; empty without trajectory), computed with the default half width when the flag is off.
    SINGLE PICTURE (--single, on by default; --no-single to skip): the whole street in ONE png, turned so that the main
      axis of the trajectory (PCA) runs left to right, at most --single-width px wide (a longer street gets a coarser
      pixel, it is never split). Instead of x / y ticks: a chainage ruler (distance along the axis, every 50 m), UTM x, y of
      the start and the end in the header, a bar chart of damages per 50 m under the picture, scale bar, north arrow
      turned to the real north. Symbols have a fixed pixel size (blended, so overlapping ones stay visible), numbers on
      potholes and alligators, legend with counts and totals, title = --title (default: the folder name) + date.
    Only cloud points within --corridor m of a damage or the trajectory are used. Every raster is filled while the
    cloud files are streamed in chunks (a few passes over the files; memory = the rasters of one batch + at most
    --z-max-points points for z).
    Writes in --out-dir:
      map_<style>_single.png  the single picture (one per style); map_single_index.csv = how to find a point in it
      comparison_styles.png   with --style all: grid of the single pictures, each with its style name
      overview_XX.png         the whole street in strips (--strip-m long, --overview-cell m per pixel), north up: cracks =
                              red dots, alligator = magenta footprints, manholes = cyan rings, potholes = orange rings (fixed
                              pixel size), numbers, legend with counts, ticks every 50 m, scale bar, north arrow
                              (style other than the default: name_<style>.png; with --style all the strips use lidar-intensity)
      overview_index.csv      extent of every strip and where the raster starts in the png (to georeference it)
      tiles/tile_NNN_<xmin>_<ymin>.png   detail tiles --tile-m x --tile-m at --cell m per cell (--zoom 1 or 2),
                              ONLY tiles with a damage: real footprints, the #number of damages_clean.csv, ticks every 10 m
                              (--tile-style, default = --style; with all: lidar-intensity)
      tiles_index.csv         tile file, extent, number of damages, their numbers (+ raster offset and pixels per metre)
      damages_3d.csv          num, group, x, y, z, length_m, area_m2, score, n_panos, z_dist_m; z = median z of the
                              --z-k nearest cloud points (empty without cloud or when the nearest point is > out_dist m away)
      damages_3d.geojson      the footprints as PolygonZ (every vertex gets the z of the centre), damages_3d_points.geojson = centres (Point Z)
      outside_main_road.csv   damages outside the main road: num, group, x, y, length_m, area_m2
      damage_map_summary.txt  counts per group, files written, cell sizes, points read / kept / used for z, time
    Only cloud points within --corridor m of a damage or the trajectory are used. Every raster is filled while the
    cloud files are streamed in chunks (a few passes over the files; memory = the rasters of one batch + at most
    --z-max-points points for z).
    Writes in --out-dir:
      overview_XX.png         the whole street in strips (--strip-m long, --overview-cell m per pixel): cracks = red dots,
                              alligator = magenta footprints, manholes = cyan rings, potholes = orange rings (fixed pixel
                              size), numbers on potholes / alligators, legend with counts, ticks every 50 m, scale bar, north arrow
      overview_index.csv      extent of every strip and where the raster starts in the png (to georeference it)
      tiles/tile_NNN_<xmin>_<ymin>.png   detail tiles --tile-m x --tile-m at --cell m per cell (--zoom 1 or 2),
                              ONLY tiles with a damage: real footprints, the #number of damages_clean.csv, ticks every 10 m
      tiles_index.csv         tile file, extent, number of damages, their numbers (+ raster offset and pixels per metre)
      damages_3d.csv          num, group, x, y, z, length_m, area_m2, score, n_panos, z_dist_m; z = median z of the
                              --z-k nearest cloud points (empty without cloud or when the nearest point is > out_dist m away)
      damages_3d.geojson      the footprints as PolygonZ (every vertex gets the z of the centre), damages_3d_points.geojson = centres (Point Z)
      damage_map_summary.txt  counts per group, files written, cell sizes, points read / kept / used for z, time
    The cloud is thinned to at most --z-max-points random points for z (the number is in the log).
    3D viewing: QGIS: View > 3D Map Views, elevation of the layer from the z of the vector layer (or add the .las as a
    Point Cloud layer); CloudCompare: import damages_3d.csv as points (columns x y z), scalar field = group number.
    Example: python damage_pipeline.py damage-map --damages D:\\run\\clean\\damages_clean.geojson --cloud D:\\Lidar\\a.las
             --traj D:\\pano\\a.csv --out-dir D:\\run\\map --style all --title "Section 1"
    """
    _MAP_PAPER["on"] = bool(getattr(a, "paper", False))
    t0 = time.time()
    c = lambda key, v: _map_cfg(key) if v is None else v
    cell, ov_cell = c("cell", a.cell), c("overview_cell", a.overview_cell)
    corridor, tile_m, strip_m = c("corridor", a.corridor), c("tile_m", a.tile_m), c("strip_m", a.strip_m)
    zoom, bg = int(c("zoom", a.zoom)), c("background", a.background)
    z_k, z_max = int(c("z_k", a.z_k)), int(c("z_max_points", a.z_max_points))
    style = c("style", a.style)
    single_on = bool(c("single", a.single))
    single_w = int(c("single_width", a.single_width))
    halfwidth = c("road_halfwidth", a.road_halfwidth)
    if a.footprint_cell is not None:
        CFG["map"]["footprint_cell"] = a.footprint_cell
    if a.footprint_points is not None:
        CFG["map"]["footprint_min_pts"] = a.footprint_points
    metric = c("density_metric", a.density_metric)
    if zoom < 1 or cell <= 0 or ov_cell <= 0 or tile_m <= 0 or strip_m <= 0 or single_w < 100:
        sys.exit("--zoom must be >= 1, --single-width >= 100 and --cell, --overview-cell, --tile-m, --strip-m must be > 0")
    if style != "all" and style not in _MAP_STYLES:
        sys.exit(f"--style must be one of {_MAP_STYLES + ['all']}")
    if style == "all":                                     # one single picture per style + the comparison sheet
        single_styles, strip_style, tile_style = list(_MAP_STYLES), "lidar-intensity", "lidar-intensity"
        if not single_on:
            log("--style all needs the single pictures: --single is switched on")
            single_on = True
    else:
        single_styles, strip_style, tile_style = [style], style, style
    if a.tile_style:
        if a.tile_style not in _MAP_STYLES:
            sys.exit(f"--tile-style must be one of {_MAP_STYLES}")
        tile_style = a.tile_style
    out_dir = ensure_dir(a.out_dir)

    # 1. the damages (nothing is lost silently)
    all_dmg, n_file, skipped = _map_read_damages(a.damages)
    left, rows = n_file, [("damages in the file", n_file)]
    for why, n in skipped.items():
        left -= n
        rows.append((f"after skipping: {why} ({n})", left))
    rows.append(("damages used for the maps", len(all_dmg)))
    funnel_print("DAMAGE MAP: damages", rows)
    if not all_dmg:
        msg = "no damages to draw (the file has 0 usable features): no map written"
        log(msg)
        with open(os.path.join(out_dir, "damage_map_summary.txt"), "w", encoding="utf-8") as f:
            f.write(msg + "\n")
        return 0
    title_s = a.title
    if not title_s:
        dd = os.path.dirname(os.path.abspath(a.damages)) if not os.path.isdir(a.damages) else os.path.abspath(a.damages)
        title_s = os.path.basename(dd)
        if title_s.lower() == "clean":
            title_s = os.path.basename(os.path.dirname(dd)) or title_s

    # 2. trajectory (optional)
    traj_xy = None
    if a.traj:
        tr = load_traj(a.traj)
        traj_xy = np.array([t["c"][:2] for t in tr]) if tr else None
        log(f"trajectory: {len(tr)} positions" + ("" if tr else " [warning] none read: no van path drawn"))

    # 3. cloud files
    files = []
    if a.cloud or a.cloud_dir:
        files = _loc_cloud_files(a.cloud, a.cloud_dir, a.cloud_glob or _map_cfg("cloud_glob"))
        files = [f for f in files if os.path.exists(f)]
        if not files:
            sys.exit("no cloud file found with --cloud / --cloud-dir")
        try:
            __import__("laspy")                           # only to see that it is installed
            from scipy.spatial import cKDTree
        except Exception:
            sys.exit('cannot import laspy / scipy. Install:  pip install "laspy[lazrs]" scipy')
        log(f"cloud: {len(files)} file(s)")
    else:
        log("no cloud given: dark background, z stays empty")
        bg = "none"
    if bg not in ("intensity", "height", "none"):
        sys.exit("--background must be intensity, height or none")

    # all damages: centres, street frame, which data gives the road footprint
    dxy_all = np.array([(d["cx"], d["cy"]) for d in all_dmg])
    anchors_all = dxy_all if traj_xy is None else np.vstack([dxy_all, traj_xy])
    geo0 = _map_street_geo(anchors_all, traj_xy, dxy_all)
    _MAP_NUMBERS[0] = not getattr(a, "no_numbers", False)
    main_road = bool(a.main_road)
    main_dmg = main_road if a.main_damages is None else bool(a.main_damages)
    main_hw, main_open = c("main_halfwidth", a.main_halfwidth), _map_cfg("main_open_m")
    if (main_road or main_dmg) and traj_xy is None:
        sys.exit("--main-road / --main-damages need the trajectory (--traj): the main road is the carriageway the van "
                 "drove on, it cannot be found without it. Add --traj <trajectory csv>.")
    no_ov, no_tl = bool(a.no_overview), bool(a.no_tiles)
    used_styles = set(single_styles if single_on else []) | ({strip_style} if not no_ov else set()) \
        | ({tile_style} if not no_tl else set())
    schem = [s for s in used_styles if s in ("schematic-light", "schematic-dark", "density")]
    fp_src = "none"
    if schem or main_road:                                 # which data gives the road footprint
        if files:
            fp_src = "cloud"
            log(f"road footprint: from the cloud, occupied cells of {_map_cfg('footprint_cell'):g} m "
                f"with >= {_map_cfg('footprint_min_pts')} points, holes closed, specks removed")
        elif traj_xy is not None:
            fp_src = "trajectory"
            log(f"road footprint: NO cloud, so the trajectory buffered by {halfwidth:g} m on each side")
        else:
            log(f"[warning] styles {sorted(schem)} need a road footprint but there is no cloud and no trajectory: no road drawn")
    if main_road:
        log(f"main road only: footprint within {main_hw:g} m of the trajectory, connected to the van path, "
            f"open {main_open:g} m, small holes closed")
    # state of the cloud passes
    st = dict(points_read=0, points_kept=0, files_skipped=set(), files_failed={}, has_int={}, zref=None)
    sample_xyz = np.zeros((0, 4))
    rendered = Counter()
    lo = hi = None
    mode = bg
    acc = bool(files) and any(s != "lidar-intensity" or bg != "none" for s in used_styles)
    corr_rect = (anchors_all.min(axis=0) - corridor).tolist() + (anchors_all.max(axis=0) + corridor).tolist()
    union = lambda b: [j["wrect"] for j in b]
    corr_tree = cKDTree(anchors_all) if files else None
    sample = _MapSample(z_max) if files else None
    fp_job = None                                          # small raster (0.25 m) of the whole street: main road test
    if traj_xy is not None:
        fp_job = _map_plan_single(anchors_all, geo0, _map_cfg("footprint_cell"), min(corridor, _map_cfg("ov_margin_m")),
                                  _map_cfg("ov_max_px"), _map_cfg("ov_max_px"))
        fp_job.update(kind="fp", styles=[], name="")
    fp_stats = [None]
    for d in all_dmg:
        d["in_main"], d["faded"] = None, False

    def finish_sample():
        """after the first pass: the z sample and the grey stretch of the intensity background"""
        nonlocal sample_xyz, lo, hi, mode
        sample_xyz = sample.result()
        if st["points_read"] == 0:
            log("[warning] no cloud point read: wrong cloud, wrong area or other coordinate system? "
                "Damages are drawn on the dark background.")
        if bg == "intensity":                              # intensity needs some variation, else height
            ivals = sample_xyz[:, 3] if len(sample_xyz) else np.zeros(0)
            no_int = [n for n, h_ in st["has_int"].items() if not h_]
            if len(ivals):
                lo, hi = np.percentile(ivals, [_map_cfg("pct_lo"), _map_cfg("pct_hi")])
            if no_int or not len(ivals) or hi - lo <= 0:
                why = "no intensity dimension in " + ", ".join(no_int) if no_int else "no intensity variation in the cloud"
                if len(ivals):
                    log(f"[note] {why}: background = height instead")
                    mode = "height"

    def membership():
        """in_main_road of every damage (always computed when there is a trajectory)"""
        res, stt = _map_membership(fp_job, "cloud" if files else "trajectory", traj_xy, geo0, all_dmg, halfwidth, main_hw,
                                   main_open)
        fp_stats[0] = stt
        for d, m in zip(all_dmg, res):
            d["in_main"] = m
        if all(m is None for m in res) and res:
            log("[warning] the main road shape is empty (no cloud near the trajectory?): in_main_road stays empty, "
                "no damage is excluded")

    fp_done = False
    if fp_job is not None and files and (main_road or main_dmg):    # the damages must be known before the pictures are planned
        log("pre-pass over the cloud: z sample + main road shape")
        _map_pass(files, [fp_job], corr_tree, corridor, sample, st, union([fp_job]) + [tuple(corr_rect)])
        fp_done = True
        finish_sample()
        membership()
    elif fp_job is not None and not files:
        membership()
    outside_main = [d for d in all_dmg if d["in_main"] is False]
    if main_dmg:
        damages = [d for d in all_dmg if d["in_main"] is not False]
    else:
        damages = list(all_dmg)
        if main_road:
            for d in outside_main:
                d["faded"] = True                          # drawn anyway, faded
    if fp_stats[0] is not None and (main_road or main_dmg):
        s_ = fp_stats[0]
        log(f"main road shape: road footprint {s_['raw']:.0f} m2; removed by (a) farther than {main_hw:g} m from the "
            f"trajectory {s_['a']:.0f} m2, (b) not connected to the van path (islands, side streets) {s_['b']:.0f} m2, "
            f"(c) thin spurs (open {main_open:g} m, then holes closed) {s_['c']:.0f} m2; main road {s_['final']:.0f} m2")
        funnel_print("DAMAGE MAP: main road", [("damages", len(all_dmg)),
                                               (f"after removing damages outside the main road ({len(outside_main)})",
                                                len(all_dmg) - len(outside_main) if main_dmg else len(all_dmg))])
    kept = [d for d in damages if not d["faded"]]
    n_kept = len(kept)
    cnt_group = Counter(d["group"] for d in kept)
    if not kept:
        log("no damage left on the main road: no picture is drawn (the 3D files and outside_main_road.csv are written)")
        no_ov = no_tl = True
        single_on = False
    dxy = np.array([(d["cx"], d["cy"]) for d in damages]).reshape(-1, 2)
    knp = np.array([not d["faded"] for d in damages], bool)
    kd = dxy[knp]
    anchors = dxy if traj_xy is None else np.vstack([dxy, traj_xy])      # the pictures also hold faded damages
    geo = _map_street_geo(np.vstack([kd, traj_xy]) if traj_xy is not None else kd, traj_xy, kd) if (len(kd) or traj_xy is not None) else geo0
    log(f"street axis: angle {geo['angle']:.1f} deg from east, length along the axis {geo['length']:.0f} m "
        f"(start E {geo['start_xy'][0]:.0f} N {geo['start_xy'][1]:.0f}, end E {geo['end_xy'][0]:.0f} N {geo['end_xy'][1]:.0f})")
    dens = dict(vals=_map_bins(damages, geo, _map_cfg("density_bin_m"), metric), bin_m=_map_cfg("density_bin_m"))
    bars = _map_bins(damages, geo, _map_cfg("bar_bin_m"), "count")

    # 4. plan the rasters: overview strips, the single picture and detail tiles
    strips, tiles, singles = [], [], []
    if not no_ov:
        strips, strip_used = _map_plan_strips(anchors, strip_m, ov_cell, min(corridor, _map_cfg("ov_margin_m")),
                                              _map_cfg("ov_max_px"))
        for k, s in enumerate(strips, 1):
            s.update(kind="strip", name=_map_name(f"overview_{k:02d}.png", strip_style), k=k, styles=[strip_style], rot=None)
        if strip_used < strip_m:
            log(f"strip length reduced from {strip_m:g} m to {strip_used:g} m (image would be bigger than "
                f"{_map_cfg('ov_max_px')} px)")
    if single_on:
        sj = _map_plan_single(anchors, geo, ov_cell, min(corridor, _map_cfg("ov_margin_m")), single_w, _map_cfg("ov_max_px"))
        sj.update(kind="single", name="map_single", styles=single_styles)
        singles = [sj]
        log(f"single picture: {sj['w']} x {sj['h']} px, {sj['cell']:.3f} m per pixel"
            + (f" (coarser than --overview-cell {ov_cell:g}: the street is {geo['length']:.0f} m long)" if sj["cell"] > ov_cell * 1.001 else ""))
    if not no_tl:
        tiles = _map_plan_tiles(damages, tile_m, cell)
        for t in tiles:
            t.update(styles=[tile_style], rot=None)
            t["name"] = _map_name(t["name"], tile_style)
        ensure_dir(os.path.join(out_dir, "tiles"))
    for j in strips + tiles:
        j["wrect"] = (j["x0"], j["ytop"] - j["h"] * j["cell"], j["x0"] + j["w"] * j["cell"], j["ytop"])
    jobs = singles + strips + tiles
    log(f"planned: {len(strips)} overview strip(s), {len(singles)} single picture(s) x {len(single_styles) if single_on else 0} "
        f"style(s), {len(tiles)} detail tile(s) with damages")

    # 5. stream the cloud: first pass = corridor, z sample, first batch of rasters; further passes = more tiles
    batches = _map_pack_batches(jobs, _map_cfg("raster_budget_px"))
    ov_rows, tile_rows, single_rows = [], [], []
    date_s = time.strftime("%Y-%m-%d")
    bb = np.array([d["bbox"] for d in damages]).reshape(-1, 4)
    drawn_ov = np.zeros(len(damages), bool)
    small = {}                                             # style -> single picture (for the comparison sheet)

    def render(batch):
        """draw the finished rasters of a batch (every style of the job) and write the png files"""
        for j in batch:
            x1, y0 = j["x0"] + j["w"] * j["cell"], j["ytop"] - j["h"] * j["cell"]
            for sty in j["styles"]:
                th = _map_theme(sty)
                ctx = dict(mode=mode, lo=lo, hi=hi, zref=st["zref"] or 0.0, src=fp_src, geo=geo, dens=dens,
                           halfwidth=halfwidth, traj=_map_to_frame(j["rot"], traj_xy) if traj_xy is not None else None,
                           main=dict(on=main_road, hw=main_hw, open_m=main_open))
                base = _map_style_base(j, sty, ctx)
                ppm = 1.0 / j["cell"]
                if j["kind"] == "single":
                    uv = _map_to_frame(geo, dxy)
                    sel = []
                    for d, (u_, v_) in zip(damages, uv):
                        dd_ = dict(d)
                        dd_["ring"] = _map_to_frame(geo, d["ring"])
                        dd_["cx"], dd_["cy"] = float(u_), float(v_)
                        sel.append(dd_)
                    inside = np.ones(len(damages), bool)
                    _map_draw_traj(base, ctx["traj"], j["x0"], j["ytop"], ppm, j["w"] * j["cell"], j["h"] * j["cell"],
                                   th["traj"])
                    if sty == "density":
                        _map_draw_dots(base, sel, j["x0"], j["ytop"], ppm, sty)
                    else:
                        _map_draw_overview_symbols(base, sel, j["x0"], j["ytop"], ppm, sty, _map_cfg("sym_alpha"),
                                                   _map_cfg("alligator_min_px"))
                    nx, ny = geo["s"], -geo["c"]           # north in picture pixels (x right, y down)
                    info = dict(north=(nx, ny), bars=bars, bar_bin=_map_cfg("bar_bin_m"), u_start=geo["u_start"],
                                length=geo["length"], chain_step=_map_cfg("tick_chain_m"))
                    items = _map_legend_overview(damages, traj_xy is not None, sty)
                    cbar = None
                    if sty == "density":
                        unit = {"count": "damages", "length": "m of cracks", "area": "m2 of alligator + pothole"}[metric]
                        cbar = (f"road colour: {unit} per {dens['bin_m']:g} m of street", 0, float(dens["vals"].max()),
                                _map_density_lut())
                    if a.paper:
                        # road length = path length of the vehicle trajectory (same for every workflow of the
                        # section); a jump longer than 10 x the median frame spacing is a gap, not surveyed road
                        road_l = geo["length"]
                        if traj_xy is not None and len(traj_xy) >= 2:
                            steps = np.hypot(*np.diff(traj_xy, axis=0).T)
                            road_l = float(steps[steps <= 10 * max(float(np.median(steps)), 0.1)].sum())
                        title, ntxt = title_s, f"Road length: {road_l:.0f} m"
                    else:
                      title = f"{title_s}   {date_s}   {n_kept} damages   style: {sty}"
                      ntxt = (f"start (chainage 0) E {geo['start_xy'][0]:.0f} N {geo['start_xy'][1]:.0f}    "
                            f"end ({geo['length']:.0f} m) E {geo['end_xy'][0]:.0f} N {geo['end_xy'][1]:.0f}    "
                            f"{j['cell']:.2f} m/px, rotated {geo['angle']:.0f} deg, EPSG:25832")
                    canvas, ox, oy = _map_compose(base, j["x0"], j["ytop"], ppm, 0, title, items, _map_cfg("font_legend"), ntxt,
                                                  sty, info, cbar)
                    name = f"map_{sty}_single.png"
                    ok = imwrite_u(os.path.join(out_dir, name), canvas)
                    if ok:
                        small[sty] = canvas
                        single_rows.append(dict(file=name, style=sty, raster_x0_px=ox, raster_y0_px=oy, width_px=j["w"],
                                                height_px=j["h"], cell_m=f"{j['cell']:.5f}", u0=f"{j['x0']:.3f}",
                                                v_top=f"{j['ytop']:.3f}", xo=f"{geo['xo']:.3f}", yo=f"{geo['yo']:.3f}",
                                                cos=f"{geo['c']:.9f}", sin=f"{geo['s']:.9f}", angle_deg=f"{geo['angle']:.3f}",
                                                u_start=f"{geo['u_start']:.3f}", length_m=f"{geo['length']:.2f}"))
                    if not ok:
                        log(f"[ERROR] could not write {name}")
                    else:
                        rendered["single"] += 1
                    continue
                hit = (bb[:, 0] <= x1) & (bb[:, 2] >= j["x0"]) & (bb[:, 1] <= j["ytop"]) & (bb[:, 3] >= y0)
                sel = [damages[i] for i in np.nonzero(hit)[0]]
                if j["kind"] == "strip":
                    inside = (dxy[:, 0] >= j["x0"]) & (dxy[:, 0] < x1) & (dxy[:, 1] > y0) & (dxy[:, 1] <= j["ytop"]) & knp
                    drawn_ov[inside] = True
                    _map_draw_traj(base, traj_xy, j["x0"], j["ytop"], ppm, j["w"] * j["cell"], j["h"] * j["cell"], th["traj"])
                    if sty == "density":
                        _map_draw_dots(base, sel, j["x0"], j["ytop"], ppm, sty)
                    else:
                        _map_draw_overview_symbols(base, sel, j["x0"], j["ytop"], ppm, sty)
                    title = (f"Damage map, strip {j['k']}/{len(strips)}   x {j['x0']:.0f} - {x1:.0f} m   "
                             f"y {y0:.0f} - {j['ytop']:.0f} m   {j['cell']:g} m/px   {date_s}")
                    canvas, ox, oy = _map_compose(base, j["x0"], j["ytop"], ppm, _map_cfg("tick_ov_m"), title,
                                                  _map_legend_overview(damages, traj_xy is not None, sty),
                                                  _map_cfg("font_legend"),
                                                  f"whole street: {n_kept} damages; this strip: {int(inside.sum())}", sty)
                    ok = imwrite_u(os.path.join(out_dir, j["name"]), canvas)
                    ov_rows.append(dict(file=j["name"], xmin=f"{j['x0']:.2f}", ymin=f"{y0:.2f}", xmax=f"{x1:.2f}",
                                        ymax=f"{j['ytop']:.2f}", cell_m=j["cell"], raster_x0_px=ox, raster_y0_px=oy,
                                        width_px=j["w"], height_px=j["h"], n_damages=int(inside.sum())))
                    if not ok:
                        ov_rows.pop()
                else:
                    if zoom > 1:
                        base = cv2.resize(base, (j["w"] * zoom, j["h"] * zoom), interpolation=cv2.INTER_NEAREST)
                    ppm = zoom / j["cell"]
                    _map_draw_traj(base, traj_xy, j["x0"], j["ytop"], ppm, tile_m, tile_m, th["traj"], 2)
                    inside_ids = {id(damages[i]) for i in j["inside"]}
                    _map_draw_tile_symbols(base, sel, j["x0"], j["ytop"], ppm, inside_ids, th["tilepal"], th["under"])
                    cn = Counter(damages[i]["group"] for i in j["inside"])
                    items = [(f"{lab}: {cn[g]}", th["tilepal"][g]) for g, lab in
                             (("linear", "crack"), ("alligator", "alligator"), ("pothole", "pothole"), ("manhole", "manhole"))
                             if cn[g]]
                    if any(d.get("faded") for d in sel):
                        items.append(("outside the main road (faded)", (150, 150, 150)))
                    if traj_xy is not None:
                        items.append(("van path", th["traj"]))
                    title = (f"Tile  x {j['xmin']:.0f} - {j['xmax']:.0f}  y {j['ymin']:.0f} - {j['ymax']:.0f} m   "
                             f"{len(j['inside'])} damage(s)   {j['cell'] / zoom:g} m/px   {date_s}")
                    canvas, ox, oy = _map_compose(base, j["x0"], j["ytop"], ppm, _map_cfg("tick_tile_m"), title, items,
                                                  _map_cfg("font_legend"), None, sty)
                    ok = imwrite_u(os.path.join(out_dir, "tiles", j["name"]), canvas)
                    nums = [damages[i]["num"] for i in j["inside"]]
                    tile_rows.append(dict(tile=j["name"], xmin=f"{j['xmin']:.2f}", ymin=f"{j['ymin']:.2f}",
                                          xmax=f"{j['xmax']:.2f}", ymax=f"{j['ymax']:.2f}", n_damages=len(nums),
                                          numbers=" ".join(str(n) for n in nums), raster_x0_px=ox, raster_y0_px=oy,
                                          px_per_m=f"{ppm:.3f}"))
                    if not ok:
                        tile_rows.pop()
                if not ok:
                    log(f"[ERROR] could not write {j['name']}")
                else:
                    rendered[j["kind"]] += 1
            for key in ("n", "sI", "sZ", "mask"):
                j[key] = None                               # free the big arrays

    if files:
        if not fp_done:                                    # pass 1: z sample, main road raster, first batch of rasters
            first = ([fp_job] if fp_job is not None else []) + (batches[0] if (batches and acc) else [])
            log(f"pass 1: corridor {corridor:g} m, z sample, {len(first)} raster(s)")
            _map_pass(files, first, corr_tree, corridor, sample, st, union(first) + [tuple(corr_rect)])
            finish_sample()
            if fp_job is not None:
                membership()                               # only for the in_main_road column (the flags are off)
        for k, batch in enumerate(batches):
            if acc and (k > 0 or fp_done):
                log(f"pass {k + 1}/{len(batches)}: {len(batch)} raster(s)")
                _map_pass(files, batch, corr_tree, corridor, None, st, union(batch))
            elif not acc:
                _map_alloc(batch)
            render(batch)
        log(f"cloud points read {st['points_read']:,}; inside the corridor {st['points_kept']:,}; "
            f"kept for z {len(sample_xyz):,} (random subsample, at most {z_max:,})")
    else:
        for batch in batches:
            _map_alloc(batch)
            render(batch)

    if single_on and len(small) > 1:                       # comparison sheet of the styles
        order = {s: small[s] for s in _MAP_STYLES if s in small}
        _, ok = _map_comparison(order, _map_cfg("comp_width"), _map_cfg("comp_cols"),
                                os.path.join(out_dir, "comparison_styles.png"))
        log(f"comparison sheet with {len(order)} styles: " + ("comparison_styles.png" if ok else "[ERROR] not written"))
    small.clear()

    # 6. z and the 3D export (once, not per style)
    if files:
        z, dist = _map_z_values(sample_xyz, all_dmg, z_k, _map_cfg("out_dist") if a.out_dist is None else a.out_dist)
    else:
        z, dist = np.full(len(all_dmg), np.nan), np.full(len(all_dmg), np.nan)
    _map_write_3d(out_dir, all_dmg, z, dist)
    n_z = int(np.isfinite(z).sum())
    outside = [d["num"] for d, zz in zip(all_dmg, z) if not math.isfinite(zz)] if files else []
    write_csv(os.path.join(out_dir, "tiles_index.csv"), tile_rows,
              ["tile", "xmin", "ymin", "xmax", "ymax", "n_damages", "numbers", "raster_x0_px", "raster_y0_px", "px_per_m"])
    write_csv(os.path.join(out_dir, "overview_index.csv"), ov_rows,
              ["file", "xmin", "ymin", "xmax", "ymax", "cell_m", "raster_x0_px", "raster_y0_px", "width_px",
               "height_px", "n_damages"])
    if outside_main:
        write_csv(os.path.join(out_dir, "outside_main_road.csv"),
                  [dict(num=d["num"], group=d["group"], x=f"{d['cx']:.3f}", y=f"{d['cy']:.3f}",
                        length_m="" if not math.isfinite(d["length"]) else f"{d['length']:.2f}",
                        area_m2="" if not math.isfinite(d["area"]) else f"{d['area']:.3f}") for d in outside_main],
                  ["num", "group", "x", "y", "length_m", "area_m2"])
    if single_rows:
        write_csv(os.path.join(out_dir, "map_single_index.csv"), single_rows,
                  ["file", "style", "raster_x0_px", "raster_y0_px", "width_px", "height_px", "cell_m", "u0", "v_top", "xo",
                   "yo", "cos", "sin", "angle_deg", "u_start", "length_m"])

    # 7. funnel and summary
    n_tile_dmg = sum(r["n_damages"] for r in tile_rows)
    frows = [("damages used", n_kept),
             ("drawn in an overview strip", int(drawn_ov.sum()) if strips else 0),
             ("drawn in the single picture", n_kept if single_rows else 0),
             ("drawn in a detail tile (centre inside)", n_tile_dmg)]
    lines = ["DAMAGE MAP", f"date {date_s}", f"damages file: {a.damages}", f"title: {title_s}", ""]
    lines.append("damages per group: " + ", ".join(f"{g} {cnt_group[g]}" for g in _MAP_GROUPS))
    if main_road or main_dmg:
        oc = Counter(d["group"] for d in outside_main)
        lines.append(f"outside the main road: {len(outside_main)}, of which " + ", ".join(f"{g} {oc[g]}" for g in _MAP_GROUPS)
                     + ("  (drawn faded, listed in outside_main_road.csv)" if not main_dmg else
                        "  (not drawn, listed in outside_main_road.csv)"))
        if fp_stats[0]:
            s_ = fp_stats[0]
            lines.append(f"main road shape {s_['final']:.0f} m2 of {s_['raw']:.0f} m2; removed by (a) distance {s_['a']:.0f} m2, "
                         f"(b) not connected {s_['b']:.0f} m2, (c) spurs {s_['c']:.0f} m2 (half width {main_hw:g} m)")
    lines += [f"damages in the file {n_file}, skipped {sum(skipped.values())}"
              + ("".join(f" ({k}: {v})" for k, v in skipped.items()))]
    lines += [f"style: {style} (strips: {strip_style}, tiles: {tile_style}); road footprint: {fp_src}",
              f"street axis {geo['angle']:.1f} deg, length along the axis {geo['length']:.0f} m, "
              f"single pictures written {rendered['single']}" + (f", {singles[0]['w']} x {singles[0]['h']} px at "
                                                               f"{singles[0]['cell']:.3f} m/px" if singles else ""),
              f"overview strips written {rendered['strip']} (of {len(strips)} planned), cell {ov_cell:g} m, "
              f"strip length {strip_m:g} m",
              f"detail tiles written {rendered['tile']} (of {len(tiles)} planned), tile {tile_m:g} m, cell {cell:g} m, "
              f"zoom {zoom} -> {cell / zoom:g} m/px"]
    lines.append(f"background (lidar-intensity): {mode if files else 'none (no cloud)'}; cloud files {len(files)}")
    if files:
        lines += [f"cloud points read {st['points_read']:,}, inside the corridor ({corridor:g} m) {st['points_kept']:,}, "
                  f"used for z {len(sample_xyz):,} (random subsample, limit {z_max:,})",
                  f"files not read (outside the corridor): {len(st['files_skipped'])}; files with a read error: "
                  f"{len(st['files_failed'])}",
                  f"damages with a z: {n_z}; damages outside the cloud (nearest cloud point farther than "
                  f"{_map_cfg('out_dist') if a.out_dist is None else a.out_dist:g} m, drawn on the dark background, z empty): "
                  f"{len(outside)}" + (f"  numbers: {outside[:30]}" + (" ..." if len(outside) > 30 else "") if outside else "")]
        if st["files_failed"]:
            lines.append("[WARNING] unreadable files: " + ", ".join(st["files_failed"]))
    else:
        lines.append("z not computed (no cloud)")
    lines.append(f"time {time.time() - t0:.1f} s")
    funnel_print("DAMAGE MAP: what was drawn", frows)
    text = "\n".join(lines)
    log(text)
    with open(os.path.join(out_dir, "damage_map_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    log(f"wrote the maps and the 3D files in {out_dir}")
    return 0


def register_damage_map(sub):
    p = sub.add_parser("damage-map", help="top-down overview strips + single picture + detail tiles + 3D export of the clean damages",
                       description=cmd_damage_map.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--damages", required=True, help="damages_clean.geojson (or .csv, or the clean folder)")
    p.add_argument("--cloud", nargs="+", default=[], help="LiDAR ground cloud: .las/.laz files, folders or wildcards (background + z)")
    p.add_argument("--cloud-dir", nargs="+", default=[], help="folder(s) with ground tiles")
    p.add_argument("--cloud-glob", default=None, help="file pattern inside a folder (CFG)")
    p.add_argument("--traj", default=None, help="trajectory csv: the van path is drawn as a thin line")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--style", default=None,
                   help="lidar-intensity (CFG) | lidar-height | schematic-light | schematic-dark | density | all")
    p.add_argument("--tile-style", default=None, help="style of the detail tiles (default: --style; with all: lidar-intensity)")
    p.add_argument("--title", default=None, help="section name in the title of the single picture (default: the folder name)")
    p.add_argument("--single", action=argparse.BooleanOptionalAction, default=None,
                   help="ONE picture of the whole street, rotated to run left-right (CFG: on); --no-single to skip it")
    p.add_argument("--single-width", type=int, default=None, help="width of the single picture in pixels (CFG 6000); a longer street gets a coarser pixel")
    p.add_argument("--footprint-cell", type=float, default=None, help="road footprint from the cloud: cell size, m (CFG 0.25)")
    p.add_argument("--footprint-points", type=int, default=None, help="... a cell is road if it holds at least this many points (CFG 3)")
    p.add_argument("--road-halfwidth", type=float, default=None, help="no cloud: road footprint = trajectory buffered by this, m (CFG 7)")
    p.add_argument("--main-road", action="store_true",
                   help="only the carriageway the van drove on: road shape within --main-halfwidth of the trajectory, connected to it (needs --traj)")
    p.add_argument("--main-halfwidth", type=float, default=None, help="--main-road: half width around the trajectory, m (CFG 8)")
    p.add_argument("--main-damages", action=argparse.BooleanOptionalAction, default=None,
                   help="damages outside the main road are not drawn but listed in outside_main_road.csv (default: follows --main-road); "
                        "--no-main-damages draws them faded")
    p.add_argument("--density-metric", choices=["count", "length", "area"], default=None,
                   help="density style: damages per 10 m of street, or crack length, or alligator + pothole area (CFG count)")
    p.add_argument("--background", choices=["intensity", "height", "none"], default=None,
                   help="grey background of lidar-intensity (CFG: intensity; falls back to height without intensity)")
    p.add_argument("--cell", type=float, default=None, help="detail tile cell size, m (CFG 0.05)")
    p.add_argument("--overview-cell", type=float, default=None, help="overview m per pixel (CFG 0.1)")
    p.add_argument("--corridor", type=float, default=None, help="cloud points farther than this (m) from damages / van path are ignored (CFG 25)")
    p.add_argument("--tile-m", type=float, default=None, help="detail tile size, m (CFG 40)")
    p.add_argument("--strip-m", type=float, default=None, help="overview strip length, m (CFG 300)")
    p.add_argument("--zoom", type=int, default=None, help="detail tile image zoom, 1 or 2 (CFG 1)")
    p.add_argument("--z-k", type=int, default=None, help="z = median of this many nearest cloud points (CFG 5)")
    p.add_argument("--z-max-points", type=int, default=None, help="cloud points kept for z, random subsample (CFG 3000000)")
    p.add_argument("--out-dist", type=float, default=None, help="damage farther than this (m) from any cloud point = outside the cloud (CFG 2)")
    p.add_argument("--paper", action="store_true", help="paper layout: legend with full names (all crack types as one "
                   "'Cracks (alligator, longitudinal, transverse)' class), header = title + road length only")
    p.add_argument("--no-numbers", action="store_true", help="do not write the #number next to alligators / potholes in the pictures (the csv keeps them)")
    p.add_argument("--no-overview", action="store_true", help="do not draw the overview strips")
    p.add_argument("--no-tiles", action="store_true", help="do not draw the detail tiles")
    p.set_defaults(func=cmd_damage_map)
# =====================================================================================================
# BLOCK 6c - `validate`: compare the damages of the pipeline with an EXPERT reference layer (e.g. the manual damage
# regions digitised in LiDAR360 MLS: images + point cloud). Prefix _val_. Needs _map_read_damages (b6b), load_traj (b1).
# The reference is a shapefile (.shp + .dbf) or GeoJSON in the SAME projected CRS as the pipeline. A small shapefile
# reader is built in (no GDAL / geopandas needed). No reprojection: the CRS is checked, not converted.
# =====================================================================================================
CFG_ADD_VAL = {"validate": {
    "tol_m": 1.0,             # a pipeline damage and a reference feature 'touch' when closer than this (m)
    "max_dist_m": 15.0,       # reference features farther than this from the van trajectory are outside what it could see
    "seg_m": 10.0,            # road segment length (m) of the segment-level agreement
    "cover_pad_m": 3.0,       # a road segment counts in the segment level only if a panorama lies within this many m of it
                              # (a jump in the trajectory = no images there: those segments are not true negatives); <0 = off
    "boot_n": 1000, "boot_seed": 1, "alpha": 0.05,   # bootstrap over road segments, 95 % interval
    "groups": ["linear", "alligator", "pothole"],    # compared groups (manhole is not a damage)
    "min_recall": 0.0, "min_precision": 0.0, "min_seg_f1": 0.0,   # acceptance criteria, 0 = none. SET THEM BEFORE LOOKING.
    "top_values": 15,         # inspect table: most frequent values shown per attribute
    "chance_shifts_m": [5.0, 10.0, 20.0],   # chance control: pipeline layer moved along the road by +-these distances (0 = off)
    "plot_row_m": 100.0,      # comparison maps: length of road drawn in one row (m)
    "plot_dpi": 200,
}}


def _val_read_dbf(path):
    """.dbf -> (field names, [dict per record, None for deleted records]). Record i belongs to shape i."""
    import struct
    with open(path, "rb") as f:
        b = f.read()
    nrec = struct.unpack("<I", b[4:8])[0]
    hlen, rlen = struct.unpack("<HH", b[8:12])
    fields, pos = [], 32
    while pos + 32 <= hlen and b[pos] != 0x0D:
        name = b[pos:pos + 11].split(b"\0")[0].decode("ascii", "replace")
        fields.append((name, chr(b[pos + 11]), b[pos + 16]))
        pos += 32
    recs = []
    for i in range(nrec):
        rec = b[hlen + i * rlen: hlen + (i + 1) * rlen]
        if len(rec) < rlen:
            break
        if rec[:1] == b"*":
            recs.append(None)
            continue
        d, o = {}, 1
        for name, typ, ln in fields:
            raw = rec[o:o + ln]
            o += ln
            try:
                s = raw.decode("utf-8")
            except UnicodeDecodeError:
                s = raw.decode("latin-1")
            s = s.strip().strip("\0")
            if typ in "NF":
                try:
                    v = float(s) if s else None
                    d[name] = int(v) if (v is not None and typ == "N" and v == int(v) and "." not in s) else v
                except ValueError:
                    d[name] = None
            elif typ == "L":
                d[name] = s.upper() in ("Y", "T")
            else:
                d[name] = s
        recs.append(d)
    return [f[0] for f in fields], recs


def _val_ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


def _val_polygon_from_rings(rings):
    """shapefile rings: clockwise = outer, counter-clockwise = hole."""
    from shapely.geometry import Polygon
    from shapely.validation import make_valid
    outers, holes = [], []
    for r in rings:
        if len(r) < 4:
            continue
        (outers if _val_ring_area(r) < 0 else holes).append(r)
    if not outers:                                       # wrong orientation everywhere: every ring is an outer ring
        outers, holes = holes, []
    polys = [Polygon(o) for o in outers]
    holes_of = [[] for _ in polys]
    for h in holes:
        pt = Polygon(h).representative_point()
        cand = [k for k, p in enumerate(polys) if p.contains(pt)]
        if cand:
            holes_of[min(cand, key=lambda k: polys[k].area)].append(h)
    out = []
    for o, hs in zip(outers, holes_of):
        p = Polygon(o, hs)
        out.append(p if p.is_valid else make_valid(p))
    from shapely.ops import unary_union
    return unary_union(out) if len(out) > 1 else (out[0] if out else None)


def _val_read_shp(path):
    """.shp -> list of shapely geometries (None for null shapes). Point, MultiPoint, PolyLine, Polygon (+Z / M)."""
    import struct
    from shapely.geometry import Point, MultiPoint, LineString, MultiLineString
    with open(path, "rb") as f:
        b = f.read()
    if len(b) < 100 or struct.unpack(">i", b[:4])[0] != 9994:
        sys.exit(f"[error] {path} is not a shapefile (.shp)")
    out, pos = [], 100
    while pos + 8 <= len(b):
        clen = struct.unpack(">i", b[pos + 4:pos + 8])[0] * 2
        c = b[pos + 8:pos + 8 + clen]
        pos += 8 + clen
        if len(c) < 4:
            break
        t = struct.unpack("<i", c[:4])[0]
        if t == 0:
            out.append(None)
        elif t in (1, 11, 21):
            x, y = struct.unpack("<2d", c[4:20])
            out.append(Point(x, y))
        elif t in (8, 18, 28):
            n = struct.unpack("<i", c[36:40])[0]
            p = np.frombuffer(c[40:40 + 16 * n], "<f8").reshape(n, 2)
            out.append(MultiPoint(p))
        elif t in (3, 13, 23, 5, 15, 25):
            npart, npt = struct.unpack("<2i", c[36:44])
            parts = list(np.frombuffer(c[44:44 + 4 * npart], "<i4")) + [npt]
            o = 44 + 4 * npart
            xy = np.frombuffer(c[o:o + 16 * npt], "<f8").reshape(npt, 2)
            segs = [xy[parts[k]:parts[k + 1]] for k in range(npart)]
            if t in (3, 13, 23):
                ls = [LineString(s) for s in segs if len(s) >= 2]
                out.append(None if not ls else (ls[0] if len(ls) == 1 else MultiLineString(ls)))
            else:
                out.append(_val_polygon_from_rings(segs))
        else:
            sys.exit(f"[error] shape type {t} in {path} is not supported (point, multipoint, line, polygon)")
    return out


def _val_read_reference(path):
    """-> (features [dict(geom, attrs)], crs text, field names). .shp (+ .dbf, .prj) or .geojson / .json."""
    low = path.lower()
    if low.endswith(".shp"):
        geoms = _val_read_shp(path)
        base = path[:-4]
        dbf = next((base + e for e in (".dbf", ".DBF") if os.path.exists(base + e)), None)
        fields, recs = (_val_read_dbf(dbf) if dbf else ([], [{} for _ in geoms]))
        if dbf and len(recs) != len(geoms):
            sys.exit(f"[error] {path}: {len(geoms)} shapes but {len(recs)} records in the .dbf")
        feats = [dict(geom=g, attrs=r) for g, r in zip(geoms, recs) if g is not None and r is not None]
        prj = next((base + e for e in (".prj", ".PRJ") if os.path.exists(base + e)), None)
        crs = open(prj, encoding="utf-8", errors="replace").read().strip() if prj else ""
        return feats, crs, fields
    if low.endswith((".geojson", ".json")):
        from shapely.geometry import shape
        with open(path, encoding="utf-8-sig") as f:
            fc = json.load(f)
        feats = []
        for ft in fc.get("features", []):
            try:
                g = shape(ft["geometry"])
            except Exception:
                continue
            feats.append(dict(geom=g, attrs=dict(ft.get("properties") or {})))
        crs = json.dumps(fc.get("crs", {}))
        fields = list(feats[0]["attrs"]) if feats else []
        return feats, crs, fields
    sys.exit(f"[error] reference must be .shp or .geojson: {path}")


def _val_inspect_text(feats, crs, fields, top):
    kinds = Counter(f["geom"].geom_type for f in feats)
    b = np.array([f["geom"].bounds for f in feats])
    L = [f"REFERENCE LAYER: {len(feats)} features, geometry {dict(kinds)}",
         f"  extent x {b[:, 0].min():.1f} .. {b[:, 2].max():.1f}, y {b[:, 1].min():.1f} .. {b[:, 3].max():.1f}",
         f"  CRS: {crs[:160] if crs else 'no .prj / crs found'}",
         f"  total polygon area {sum(f['geom'].area for f in feats):.1f} m2, total line length "
         f"{sum(f['geom'].length for f in feats if 'Line' in f['geom'].geom_type):.1f} m"]
    for fld in fields:
        c = Counter(str(f["attrs"].get(fld)) for f in feats)
        if len(c) <= 60 or len(c) < len(feats) * 0.5:
            L.append(f"  field {fld!r}: {len(c)} distinct values: " + ", ".join(f"{k!r} x{v}" for k, v in c.most_common(top)))
        else:
            L.append(f"  field {fld!r}: {len(c)} distinct values (looks like an id / measurement)")
    return "\n".join(L)


def _val_chainage(traj):
    """trajectory rows -> (xy (N,2) of the camera, cumulative length (N,), names)."""
    xy = np.array([r["c"][:2] for r in traj], float)
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    return xy, d, [r["name"] for r in traj]


def _val_nearest(points, txy):
    """index of the nearest trajectory vertex and the distance (m) for each point (n,2)"""
    idx = np.zeros(len(points), int)
    dist = np.zeros(len(points))
    for s in range(0, len(points), 400):
        p = points[s:s + 400]
        dd = np.hypot(p[:, None, 0] - txy[None, :, 0], p[:, None, 1] - txy[None, :, 1])
        idx[s:s + 400] = dd.argmin(axis=1)
        dist[s:s + 400] = dd.min(axis=1)
    return idx, dist


def _val_touch(a_geoms, b_geoms, tol):
    """for every geometry in a: does any geometry of b lie within tol? (bbox prefilter, then exact distance)"""
    if not a_geoms:
        return np.zeros(0, bool)
    if not b_geoms:
        return np.zeros(len(a_geoms), bool)
    bb = np.array([g.bounds for g in b_geoms])
    out = np.zeros(len(a_geoms), bool)
    for i, g in enumerate(a_geoms):
        x0, y0, x1, y1 = g.bounds
        near = np.where((bb[:, 0] <= x1 + tol) & (bb[:, 2] >= x0 - tol) & (bb[:, 1] <= y1 + tol) & (bb[:, 3] >= y0 - tol))[0]
        out[i] = any(g.distance(b_geoms[j]) <= tol for j in near)
    return out


def _val_kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    if n == 0:
        return 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def _val_prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _val_boot(seg_mat, fn, n, seed, alpha):
    """seg_mat (nseg, k) counts per road segment; fn(sums) -> tuple of metrics. Returns [(lo, hi)] per metric."""
    rng = np.random.default_rng(seed)
    nseg = len(seg_mat)
    if nseg < 2 or n <= 0:
        return None
    idx = rng.integers(0, nseg, size=(n, nseg))
    vals = np.array([fn(seg_mat[i].sum(axis=0)) for i in idx])
    return [(float(np.percentile(vals[:, k], 100 * alpha / 2)), float(np.percentile(vals[:, k], 100 * (1 - alpha / 2))))
            for k in range(vals.shape[1])]


def _val_compare(pipe, ref, txy, chain, names, groups, tol, seg_m, max_dist, boot_n, seed, alpha, chance_shifts=(), cover_pad=-1.0):
    """pipe / ref: lists of dict(group, geom). Returns dict(per_group, segments, ref_miss, pipe_unsup, excluded)."""
    pxy = np.array([[d["geom"].centroid.x, d["geom"].centroid.y] for d in pipe]).reshape(-1, 2)
    rxy = np.array([[d["geom"].centroid.x, d["geom"].centroid.y] for d in ref]).reshape(-1, 2)
    pi, pd_ = _val_nearest(pxy, txy) if len(pxy) else (np.zeros(0, int), np.zeros(0))
    ri, rd_ = _val_nearest(rxy, txy) if len(rxy) else (np.zeros(0, int), np.zeros(0))
    excluded = int((rd_ > max_dist).sum()) if max_dist > 0 else 0
    ref_in = [k for k in range(len(ref)) if max_dist <= 0 or rd_[k] <= max_dist]
    pipe_in = [k for k in range(len(pipe)) if max_dist <= 0 or pd_[k] <= max_dist]
    nseg = int(chain[-1] // seg_m) + 1
    if cover_pad >= 0:
        cov = np.array([bool(((chain >= s * seg_m - cover_pad) & (chain <= (s + 1) * seg_m + cover_pad)).any()) for s in range(nseg)])
    else:
        cov = np.ones(nseg, bool)
    out = dict(cover=cov, per_group={}, segments=[], ref_miss=[], pipe_unsup=[], excluded=excluded, nseg=nseg,
               n_ref_in=len(ref_in), n_pipe_in=len(pipe_in), skipped_pipe=len(pipe) - len(pipe_in))
    out["status"] = {}
    out["pipe_not_compared"] = [pipe[k]["geom"] for k in pipe_in if pipe[k]["group"] not in groups]
    out["chance"] = _val_chance(pipe, ref, txy, groups, tol, chance_shifts, max_dist) if chance_shifts else []
    for g in groups:
        R = [k for k in ref_in if ref[k]["group"] == g]
        P = [k for k in pipe_in if pipe[k]["group"] == g]
        Ro = [k for k in ref_in if ref[k]["group"] != g]
        Po = [k for k in pipe_in if pipe[k]["group"] != g]
        r_same = _val_touch([ref[k]["geom"] for k in R], [pipe[k]["geom"] for k in P], tol)
        r_other = _val_touch([ref[k]["geom"] for k in R], [pipe[k]["geom"] for k in Po], tol)
        p_same = _val_touch([pipe[k]["geom"] for k in P], [ref[k]["geom"] for k in R], tol)
        p_other = _val_touch([pipe[k]["geom"] for k in P], [ref[k]["geom"] for k in Ro], tol)
        out["status"][g] = dict(ref=[(ref[k]["geom"], bool(r_same[j]), bool(r_other[j])) for j, k in enumerate(R)],
                                pipe=[(pipe[k]["geom"], bool(p_same[j]), pipe[k].get("box")) for j, k in enumerate(P)])
        r_box = _val_touch([ref[k]["geom"] for k in R], [(pipe[k].get("box") or pipe[k]["geom"]) for k in P], tol)
        seg = np.zeros((nseg, 4))                          # ref, ref found, pipe, pipe supported
        sa = np.zeros((nseg, 3))                           # ref area, pipe area, pipe length
        for j, k in enumerate(R):
            s = min(int(chain[ri[k]] // seg_m), nseg - 1)
            seg[s, 0] += 1
            seg[s, 1] += bool(r_same[j])
            sa[s, 0] += ref[k]["geom"].area
            if not r_same[j]:
                c = ref[k]["geom"].centroid
                out["ref_miss"].append(dict(group=g, ref_id=ref[k]["id"], x=f"{c.x:.2f}", y=f"{c.y:.2f}",
                                            area_m2=f"{ref[k]['geom'].area:.2f}", length_m=f"{ref[k]['geom'].length:.2f}",
                                            nearest_pano=names[ri[k]], chainage_m=f"{chain[ri[k]]:.1f}",
                                            found_by_other_group="yes" if r_other[j] else "no",
                                            inside_ai_box="yes" if r_box[j] else "no"))
        for j, k in enumerate(P):
            s = min(int(chain[pi[k]] // seg_m), nseg - 1)
            seg[s, 2] += 1
            seg[s, 3] += bool(p_same[j])
            sa[s, 1] += pipe[k]["area"]
            sa[s, 2] += pipe[k]["length"] if pipe[k]["length"] == pipe[k]["length"] else 0.0
            if not p_same[j]:
                out["pipe_unsup"].append(dict(group=g, num=pipe[k]["num"], x=f"{pipe[k]['geom'].centroid.x:.2f}",
                                              y=f"{pipe[k]['geom'].centroid.y:.2f}", area_m2=f"{pipe[k]['area']:.3f}",
                                              length_m=f"{pipe[k]['length']:.2f}", score=pipe[k]["score"],
                                              nearest_pano=names[pi[k]], chainage_m=f"{chain[pi[k]]:.1f}",
                                              ref_other_group="yes" if p_other[j] else "no"))
        for s in range(nseg):
            out["segments"].append(dict(group=g, segment=s, chain_from_m=s * seg_m, chain_to_m=(s + 1) * seg_m,
                                        ref_n=int(seg[s, 0]), ref_found=int(seg[s, 1]), pipe_n=int(seg[s, 2]),
                                        pipe_supported=int(seg[s, 3]), covered="yes" if cov[s] else "no", ref_area_m2=round(sa[s, 0], 2),
                                        pipe_area_m2=round(sa[s, 1], 2), pipe_length_m=round(sa[s, 2], 2)))
        # object level
        nR, nF, nP, nS = int(seg[:, 0].sum()), int(seg[:, 1].sum()), int(seg[:, 2].sum()), int(seg[:, 3].sum())
        rec = nF / nR if nR else 0.0
        prec = nS / nP if nP else 0.0
        f1 = 2 * rec * prec / (rec + prec) if rec + prec else 0.0
        def obj_fn(s):
            r_ = s[1] / s[0] if s[0] else 0.0
            p_ = s[3] / s[2] if s[2] else 0.0
            return (r_, p_, 2 * r_ * p_ / (r_ + p_) if r_ + p_ else 0.0)
        ci_obj = _val_boot(seg[cov], obj_fn, boot_n, seed, alpha)
        # segment level: damaged yes / no
        has_r, has_p = seg[:, 0] > 0, seg[:, 2] > 0
        sm = np.stack([has_r & has_p, ~has_r & has_p, has_r & ~has_p, ~has_r & ~has_p], axis=1).astype(float)
        sm = sm[cov]                                     # segments with no panorama nearby are not scored
        tp, fp, fn_, tn = (int(v) for v in sm.sum(axis=0))
        sp, sr, sf = _val_prf(tp, fp, fn_)
        def seg_fn(s):
            p_, r_, f_ = _val_prf(s[0], s[1], s[2])
            return (r_, p_, f_, _val_kappa(*s))
        ci_seg = _val_boot(sm, seg_fn, boot_n, seed, alpha)
        def corr(a, b):
            return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")
        out["per_group"][g] = dict(
            ref_n=nR, ref_found=nF, ref_found_other=int(r_other.sum()),
            miss_in_box=int(((~r_same) & r_box).sum()), miss_out_box=int(((~r_same) & (~r_box)).sum()), pipe_n=nP, pipe_supported=nS,
            pipe_other=int(p_other.sum()), recall=rec, precision=prec, f1=f1, ci_obj=ci_obj,
            seg_tp=tp, seg_fp=fp, seg_fn=fn_, seg_tn=tn, seg_precision=sp, seg_recall=sr, seg_f1=sf,
            seg_kappa=_val_kappa(tp, fp, fn_, tn), ci_seg=ci_seg, corr_count=corr(seg[cov, 0], seg[cov, 2]),
            ref_area=float(sa[:, 0].sum()), pipe_area=float(sa[:, 1].sum()), pipe_length=float(sa[:, 2].sum()),
            corr_area=corr(sa[cov, 0], sa[cov, 1]))
    return out


def _val_parts(g):
    """a shapely geometry -> list of (xy array, is_polygon)"""
    if g.is_empty:
        return []
    if hasattr(g, "geoms"):
        return [q for h in g.geoms for q in _val_parts(h)]
    if g.geom_type == "Polygon":
        return [(np.asarray(g.exterior.coords)[:, :2], True)]
    if g.geom_type in ("LineString", "LinearRing"):
        return [(np.asarray(g.coords)[:, :2], False)]
    return []


def _val_plot(res, txy, out_dir, row_m, dpi, tol, seg_m=None):
    """Comparison maps for the paper (plan view, the road drawn straight and cut in rows of row_m metres).
    validate_map_overlay.png : expert regions (blue, filled) and AI damages (orange outline), classes compared only.
    validate_map_status.png  : expert found (green) / not found (red); AI confirmed (dark blue outline) / not confirmed
                               (magenta dashed outline); AI damages of other classes (grey): e.g. pothole, manhole.
    The road is rotated so that its main direction is horizontal; the scale is the same in both directions."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MPoly, Patch
        from matplotlib.lines import Line2D
    except Exception as e:
        log(f"[plot] matplotlib is not available ({e}); maps not drawn (pip install matplotlib)")
        return []
    c0 = txy.mean(axis=0)
    _, _, vt = np.linalg.svd(txy - c0, full_matrices=False)
    e1 = vt[0]
    e2 = np.array([-e1[1], e1[0]])
    def rot(xy):
        d = np.asarray(xy) - c0
        return np.stack([d @ e1, d @ e2], axis=1)
    tr = rot(txy)
    umin = tr[:, 0].min()
    off = np.array([umin, 0.0])
    tr = tr - off
    st = res.get("status", {})
    ref_f, ref_m, pipe_s, pipe_u, pipe_o, pipe_b = [], [], [], [], [], []
    for g, d in st.items():
        for geom, found, _o in d["ref"]:
            (ref_f if found else ref_m).append(geom)
        for geom, sup, bx in d["pipe"]:
            (pipe_s if sup else pipe_u).append(geom)
            if bx is not None:
                pipe_b.append(bx)
    pipe_o = list(res.get("pipe_not_compared", []))
    allg = ref_f + ref_m + pipe_s + pipe_u
    if not allg:
        return []
    def tparts(geoms):
        out = []
        for g in geoms:
            for xy, isp in _val_parts(g):
                out.append((rot(xy) - off, isp))
        return out
    P = dict(ref_f=tparts(ref_f), ref_m=tparts(ref_m), pipe_s=tparts(pipe_s), pipe_u=tparts(pipe_u), pipe_o=tparts(pipe_o),
             pipe_b=tparts(pipe_b))
    allxy = np.vstack([xy for k in P for xy, _ in P[k]] + [tr])
    vlo, vhi = float(allxy[:, 1].min()) - 1.5, float(allxy[:, 1].max()) + 1.5
    ulen = float(max(allxy[:, 0].max(), 1.0))
    row_m = max(float(row_m), 10.0)
    nrow = int(np.ceil(ulen / row_m))
    width_in = 14.0
    row_in = max(width_in * (vhi - vlo) / row_m, 1.2)

    step_ = np.hypot(*np.diff(txy, axis=0).T)
    gaps = [(float(tr[i, 0]), float(tr[i + 1, 0])) for i in range(len(step_)) if step_[i] > 15.0]
    gaps = [g for g in gaps if abs(g[1] - g[0]) > 1.0]

    def draw(path, title, layers, legend):
        fig, axes = plt.subplots(nrow, 1, figsize=(width_in, row_in * nrow + 1.1), squeeze=False)
        for r in range(nrow):
            ax = axes[r, 0]
            x0, x1 = r * row_m, (r + 1) * row_m
            ax.set_xlim(x0, x1)
            ax.set_ylim(vlo, vhi)
            ax.set_aspect("equal", adjustable="box")
            for u0, u1 in gaps:       # no panoramas here (jump in the trajectory): not compared
                if u1 >= x0 and u0 <= x1:
                    ax.axvspan(u0, u1, color="#bbbbbb", alpha=0.35, hatch="//", lw=0, zorder=0)
                    if x0 <= (u0 + u1) / 2 <= x1:
                        ax.text((u0 + u1) / 2, vhi - 1.0, "no images (gap in the trajectory), not compared", ha="center",
                                va="top", fontsize=8, color="#444444")
            ax.plot(tr[:, 0], tr[:, 1], color="#888888", lw=0.8, zorder=1)
            ax.plot(tr[:, 0], tr[:, 1], ".", color="#555555", ms=2.5, zorder=1)
            for key, kw in layers:
                for xy, isp in P[key]:
                    if xy[:, 0].max() < x0 or xy[:, 0].min() > x1:
                        continue
                    if isp:
                        ax.add_patch(MPoly(xy, closed=True, **kw))
                    else:
                        ax.plot(xy[:, 0], xy[:, 1], color=kw.get("edgecolor", "k"), lw=kw.get("linewidth", 1.0), zorder=kw.get("zorder", 2))
            ax.set_ylabel("across (m)", fontsize=8)
            ax.tick_params(labelsize=8)
            if r < nrow - 1:
                ax.set_xlabel("")
            else:
                ax.set_xlabel("along the road (m)", fontsize=9)
            ax.grid(True, lw=0.3, alpha=0.4)
        fig.suptitle(title, fontsize=11)
        fig.legend(handles=legend, loc="lower center", ncol=min(len(legend), 3), fontsize=9, frameon=False)
        fig.tight_layout(rect=(0, 0.04 + 0.02 * (len(legend) > 3), 1, 0.97))
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        return path
    outs = []
    nB, nO = len(ref_f) + len(ref_m), len(pipe_s) + len(pipe_u)
    blue, orange = "#1f77b4", "#ff7f0e"
    outs.append(draw(os.path.join(out_dir, "validate_map_overlay.png"),
                     "Expert regions (LiDAR360 MLS) and AI damages; plan view, road straightened",
                     [("ref_f", dict(facecolor=blue, edgecolor=blue, alpha=0.55, linewidth=0.8, zorder=2)),
                      ("ref_m", dict(facecolor=blue, edgecolor=blue, alpha=0.55, linewidth=0.8, zorder=2)),
                      ("pipe_s", dict(facecolor=orange, edgecolor=orange, alpha=0.15, linewidth=1.6, zorder=3)),
                      ("pipe_u", dict(facecolor=orange, edgecolor=orange, alpha=0.15, linewidth=1.6, zorder=3))],
                     [Patch(facecolor=blue, edgecolor=blue, alpha=0.55, label=f"expert ({nB})"),
                      Patch(facecolor="none", edgecolor=orange, linewidth=1.6, label=f"AI workflow ({nO})"),
                      Line2D([0], [0], color="#888888", marker=".", label="van trajectory")]))
    green, red, dblue, mag, grey = "#2ca02c", "#d62728", "#08306b", "#c2185b", "#9e9e9e"
    outs.append(draw(os.path.join(out_dir, "validate_map_status.png"),
                     f"Agreement at a tolerance of {tol:g} m",
                     [("pipe_b", dict(facecolor="none", edgecolor="#7a7a7a", linewidth=0.7, linestyle=":", zorder=1)),
                      ("pipe_o", dict(facecolor="none", edgecolor=grey, linewidth=0.8, linestyle="--", zorder=1)),
                      ("ref_f", dict(facecolor=green, edgecolor=green, alpha=0.6, linewidth=0.8, zorder=2)),
                      ("ref_m", dict(facecolor=red, edgecolor=red, alpha=0.7, linewidth=0.8, zorder=2)),
                      ("pipe_s", dict(facecolor="none", edgecolor=dblue, linewidth=1.5, zorder=3)),
                      ("pipe_u", dict(facecolor="none", edgecolor=mag, linewidth=1.5, linestyle="--", zorder=3))],
                     [Patch(facecolor=green, edgecolor=green, alpha=0.6, label=f"expert, found by the AI ({len(ref_f)})"),
                      Patch(facecolor=red, edgecolor=red, alpha=0.7, label=f"expert, missed ({len(ref_m)})"),
                      Patch(facecolor="none", edgecolor=dblue, linewidth=1.5, label=f"AI, confirmed by the expert ({len(pipe_s)})"),
                      Patch(facecolor="none", edgecolor=mag, linewidth=1.5, linestyle="--", label=f"AI, no expert region ({len(pipe_u)})"),
                      Patch(facecolor="none", edgecolor=grey, linestyle="--", label=f"AI, class not compared (e.g. manhole) ({len(pipe_o)})")]
                     + ([Patch(facecolor="none", edgecolor="#7a7a7a", linestyle=":", label=f"detector box of an outlined crack ({len(pipe_b)})")] if pipe_b else [])))
    return outs


def _val_try_shapes(path):
    """crack_shapes.geojson (from `crackshape`, FeatureCollection with crackshape = true): the REAL crack outlines.
    Returns a list of dict(group, geom, num, area, length, score) or None when the file is not such a file."""
    if os.path.isdir(path) or not path.lower().endswith(".geojson") or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8-sig") as f:
            fc = json.load(f)
    except (OSError, ValueError):
        return None
    if not (isinstance(fc, dict) and fc.get("crackshape")):
        return None
    from shapely.geometry import shape
    from shapely.validation import make_valid
    out = []
    for ft in fc.get("features", []):
        pr = ft.get("properties") or {}
        try:
            g = shape(ft["geometry"])
            g = g if g.is_valid else make_valid(g)
        except Exception:
            continue
        if g.is_empty or not isinstance(pr.get("group"), str):
            continue
        box = None
        try:
            if pr.get("box_ring"):
                from shapely.geometry import Polygon as _P
                box = _P(pr["box_ring"])
        except (TypeError, ValueError):
            box = None
        out.append(dict(group=pr["group"].strip(), geom=g, box=box, num=pr.get("num"), area=g.area,
                        length=float(pr.get("length_m") or 0.0), score=pr.get("score", ""), src=pr.get("geom_source", "")))
    return out


def _val_length_cover(pipe, ref, groups, tol, step=0.10):
    """LENGTH coverage of the expert regions: the axis of every reference region (the middle line of the long side of its
    smallest rotated rectangle, an estimate of the crack length the expert drew) is sampled every `step` m; a sample is covered
    when a pipeline damage of the same group lies within tol. Returns (rows, summary per group). Axis length is an estimate:
    a bent crack is longer than the straight axis."""
    from shapely.geometry import Point, LineString
    from shapely.ops import unary_union
    rows, summ = [], {}
    for g in groups:
        U = [d["geom"] for d in pipe if d["group"] == g]
        zone = unary_union([x.buffer(tol) for x in U]) if U else None
        has_src = any("src" in d for d in pipe if d["group"] == g)
        U2 = [d["geom"] for d in pipe if d["group"] == g and d.get("src") == "crack_outline"]    # real outlines only, no box fallback
        zone2 = unary_union([x.buffer(tol) for x in U2]) if U2 else None
        tot = cov = cov2 = 0.0
        fr = []
        for d in ref:
            if d["group"] != g:
                continue
            try:
                rr = d["geom"].minimum_rotated_rectangle
                c = list(rr.exterior.coords)[:4]
                l1 = math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]); l2 = math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1])
                mid = lambda p, q: ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
                if l1 >= l2:                       # long sides are c0-c1 and c3-c2: the axis joins the middles of the short sides
                    p0, p1 = mid(c[0], c[3]), mid(c[1], c[2])
                else:                              # long sides are c1-c2 and c0-c3
                    p0, p1 = mid(c[0], c[1]), mid(c[3], c[2])
                ax = LineString([p0, p1]); n = max(int(ax.length / step), 1)
            except Exception:
                continue
            hit = hit2 = 0
            for k in range(n):
                p = ax.interpolate((k + 0.5) / n, normalized=True)
                if zone is not None and zone.contains(p):
                    hit += 1
                if zone2 is not None and zone2.contains(p):
                    hit2 += 1
            f = hit / n
            tot += ax.length; cov += f * ax.length; cov2 += hit2 / n * ax.length; fr.append(f)
            rows.append(dict(group=g, ref_id=d["id"], axis_len_m=round(ax.length, 2), covered_m=round(f * ax.length, 2), fraction=round(f, 3),
                             covered_outline_m=round(hit2 / n * ax.length, 2)))
        if fr:
            summ[g] = dict(n=len(fr), total=tot, covered=cov, frac=cov / tot if tot else 0.0, median=float(np.median(fr)),
                           ge50=float(np.mean(np.array(fr) >= 0.5)), ge80=float(np.mean(np.array(fr) >= 0.8)),
                           outline_frac=(cov2 / tot if tot else 0.0) if has_src else None)
    return rows, summ


def _val_chance(pipe, ref, txy, groups, tol, shifts, max_dist):
    """CHANCE CONTROL. Move every pipeline damage along the road (local direction of the trajectory) by +-s metres and
    run the same object-level match. A dense reference layer can be 'found' by chance; this is the level a layer
    WITHOUT the right positions reaches. Returns rows (group, shift_m, recall, precision, f1) per shift (both signs
    averaged) and the same for 0 m (the real layer)."""
    from shapely.affinity import translate
    if not shifts or not pipe or not ref:
        return []
    pxy = np.array([[d["geom"].centroid.x, d["geom"].centroid.y] for d in pipe])
    rxy = np.array([[d["geom"].centroid.x, d["geom"].centroid.y] for d in ref])
    pi, pd_ = _val_nearest(pxy, txy)
    _, rd_ = _val_nearest(rxy, txy)
    n = len(txy)
    tang = np.zeros((len(pipe), 2))
    for k, i in enumerate(pi):
        v = txy[min(i + 1, n - 1)] - txy[max(i - 1, 0)]
        nv = float(np.hypot(*v))
        tang[k] = v / nv if nv > 0 else (1.0, 0.0)
    rows = []
    for g in groups:
        R = [d["geom"] for k, d in enumerate(ref) if d["group"] == g and (max_dist <= 0 or rd_[k] <= max_dist)]
        P = [k for k, d in enumerate(pipe) if d["group"] == g and (max_dist <= 0 or pd_[k] <= max_dist)]
        if not R or not P:
            continue
        for sft in [0.0] + list(shifts):
            signs = [1.0] if sft == 0 else [1.0, -1.0]
            rec, pre = [], []
            for sg in signs:
                moved = [translate(pipe[k]["geom"], sg * sft * tang[k][0], sg * sft * tang[k][1]) for k in P]
                rec.append(float(_val_touch(R, moved, tol).mean()))
                pre.append(float(_val_touch(moved, R, tol).mean()))
            r_, p_ = float(np.mean(rec)), float(np.mean(pre))
            rows.append(dict(group=g, shift_m=sft, recall=r_, precision=p_, f1=(2 * r_ * p_ / (r_ + p_) if r_ + p_ else 0.0)))
    return rows


def _val_fmt_ci(v, ci, k):
    return f"{v:.2f} [{ci[k][0]:.2f}-{ci[k][1]:.2f}]" if ci else f"{v:.2f}"


def _val_summary_text(res, a_info, crit):
    L = ["VALIDATION: pipeline damages vs expert reference layer", ""]
    L += a_info
    L += ["", f"road segments of {res.get('seg_m', '')} m: {res['nseg']} ({int(res['cover'].sum())} scored at segment level, "
          f"{int((~res['cover']).sum())} without a panorama nearby = gap in the trajectory, not scored); reference features used {res['n_ref_in']}, "
          f"excluded (farther than the max distance from the trajectory) {res['excluded']}; pipeline damages used "
          f"{res['n_pipe_in']} ({res['skipped_pipe']} outside that distance)", "",
          "OBJECT LEVEL (a reference feature is FOUND when a pipeline damage of the same class lies within the tolerance;",
          "a pipeline damage is SUPPORTED when a reference feature of the same class lies within the tolerance).",
          "Intervals: bootstrap over road segments.",
          f"{'class':<10}{'ref':>6}{'found':>7}{'other cls':>10}{'recall [95%]':>20}{'pipe':>7}{'support':>8}{'other cls':>10}"
          f"{'precision [95%]':>20}{'F1 [95%]':>18}"]
    for g, r in res["per_group"].items():
        c = r["ci_obj"]
        L.append(f"{g:<10}{r['ref_n']:>6}{r['ref_found']:>7}{r['ref_found_other']:>10}{_val_fmt_ci(r['recall'], c, 0):>20}"
                 f"{r['pipe_n']:>7}{r['pipe_supported']:>8}{r['pipe_other']:>10}{_val_fmt_ci(r['precision'], c, 1):>20}"
                 f"{_val_fmt_ci(r['f1'], c, 2):>18}")
    for g, r in res["per_group"].items():
        if r["ref_n"] > r["ref_found"]:
            L.append(f"  {g}: {r['ref_n'] - r['ref_found']} reference features not found: {r['miss_in_box']} lie within the tolerance of a "
                     f"detector box (the box was found, no crack line was traced near them), {r['miss_out_box']} lie outside every "
                     f"detector box (the detector missed them).")
    L += ["", "  'other cls' = within tolerance of a reference feature / pipeline damage of ANOTHER class (class confusion).",
          "  Reading precision: a real damage that the expert did not map counts as a false positive: check the list",
          "  validate_pipe_unsupported.csv in the panoramas before calling it an error.", "",
          "SEGMENT LEVEL (a segment is damaged when it holds at least one feature of the class)",
          f"{'class':<10}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>5}{'recall [95%]':>18}{'precision [95%]':>18}{'F1 [95%]':>18}{'kappa [95%]':>18}"]
    for g, r in res["per_group"].items():
        c = r["ci_seg"]
        L.append(f"{g:<10}{r['seg_tp']:>5}{r['seg_fp']:>5}{r['seg_fn']:>5}{r['seg_tn']:>5}"
                 f"{_val_fmt_ci(r['seg_recall'], c, 0):>18}{_val_fmt_ci(r['seg_precision'], c, 1):>18}"
                 f"{_val_fmt_ci(r['seg_f1'], c, 2):>18}{_val_fmt_ci(r['seg_kappa'], c, 3):>18}")
    L += ["", "TOTALS AND PER-SEGMENT CORRELATION",
          f"{'class':<10}{'ref area m2':>13}{'pipe area m2':>14}{'pipe length m':>15}{'r(count)':>10}{'r(area)':>9}"]
    for g, r in res["per_group"].items():
        L.append(f"{g:<10}{r['ref_area']:>13.1f}{r['pipe_area']:>14.1f}{r['pipe_length']:>15.1f}"
                 f"{r['corr_count']:>10.2f}{r['corr_area']:>9.2f}")
    if res.get("chance"):
        L += ["", "CHANCE CONTROL (pipeline layer moved along the road by the shift, same match rule and tolerance; shift 0 = the real layer).",
              "  If the moved layer scores almost as high as the real one, the match rule is too generous for this dense reference.",
              f"{'class':<10}{'shift m':>9}{'recall':>9}{'precision':>11}{'F1':>7}"]
        for r in res["chance"]:
            L.append(f"{r['group']:<10}{r['shift_m']:>9.1f}{r['recall']:>9.2f}{r['precision']:>11.2f}{r['f1']:>7.2f}")
    if res.get("length_cover"):
        L += ["", "LENGTH COVERAGE OF THE EXPERT CRACKS (axis of each expert region sampled every 0.1 m; covered = a pipeline damage of the same",
              "  class within the tolerance). The axis is the long side of the region's smallest rectangle: an estimate of the crack length.",
              "  Unlike FOUND (any part within the tolerance) this shows whether the AI line follows the WHOLE crack.",
              "class       regions  axis length m  covered m  covered %  median per region  regions >=50% covered  >=80% covered"]
        for g, q in res["length_cover"].items():
            L.append(f"{g:<10}{q['n']:>9}{q['total']:>15.1f}{q['covered']:>11.1f}{100 * q['frac']:>11.0f}{q['median']:>19.2f}{100 * q['ge50']:>22.0f}%{100 * q['ge80']:>13.0f}%")
            if q.get("outline_frac") is not None:
                L.append(f"  {g}: covered by the REAL crack outlines only (damages that keep their box not counted): {100 * q['outline_frac']:.0f} % of the axis length")
    if any(crit.values()):
        L += ["", "ACCEPTANCE CRITERIA (set before the comparison)"]
        for g, r in res["per_group"].items():
            for key, val, name in (("min_recall", r["recall"], "object recall"), ("min_precision", r["precision"], "object precision"),
                                   ("min_seg_f1", r["seg_f1"], "segment F1")):
                if crit[key] > 0:
                    L.append(f"  {g:<10}{name:<18}{val:.2f} >= {crit[key]:.2f}  {'PASS' if val >= crit[key] else 'FAIL'}")
    return "\n".join(L)


def cmd_validate(a):
    """validate - compare the pipeline damages with an expert reference layer (shapefile / GeoJSON).
    READS  damages_clean.geojson (or its folder / csv) from `clean`, the trajectory csv, and the reference layer, all in
           the same projected CRS (no reprojection is done: export the reference in the pipeline CRS from QGIS).
    FIRST RUN without --ref-class-field / --ref-group: prints the attribute table of the reference (fields, values,
    geometry, extent, CRS) and stops. Then give the field and the mapping of its values to pipeline classes.
    Also draws two comparison maps (needs matplotlib): validate_map_overlay.png (expert blue, AI orange) and
    validate_map_status.png (found / missed / confirmed / not confirmed); --no-plot switches them off.
    WRITES <out-dir>\\validate_summary.txt, validate_table.csv, validate_segments.csv, validate_ref_not_found.csv (expert
    damages the pipeline missed, with the nearest panorama: look at them), validate_pipe_unsupported.csv (pipeline damages
    without an expert region: look at them too), validate_reference_table.txt.
    Chance control (default shifts 5, 10, 20 m; --chance-shifts 0 switches it off): the pipeline layer is moved along the
    road and matched again; shows how much of the agreement a layer with the WRONG positions would get anyway.
    Classes: linear, alligator, pothole (manhole is not compared). --merge-groups linear+alligator=cracks joins classes on
    both sides. Criteria (--min-recall, --min-precision, --min-seg-f1) print PASS / FAIL: set them BEFORE looking at the result.
    Example: python damage_pipeline.py validate --damages D:\\run\\clean --traj D:\\run\\traj.csv --reference D:\\ref\\damage.shp
             --ref-class-field Type --ref-map "Crack=linear" "Alligator crack=alligator" "Pothole=pothole" --out-dir D:\\run\\validate"""
    v = CFG["validate"]
    ensure_dir(a.out_dir)
    for p_ in (a.traj, a.reference):
        if not os.path.exists(p_):
            sys.exit(f"[error] not found: {p_}")
    feats, crs, fields = _val_read_reference(a.reference)
    if not feats:
        sys.exit("[error] the reference layer has no usable feature")
    txt = _val_inspect_text(feats, crs, fields, v["top_values"])
    with open(os.path.join(a.out_dir, "validate_reference_table.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    if not a.ref_class_field and not a.ref_group:
        log(txt)
        log("\nNothing compared yet. Re-run with --ref-class-field <field> --ref-map \"<value>=<class>\" ... "
            "(classes: linear, alligator, pothole) or --ref-group <class> when every feature is one class.")
        return 0
    bb = np.array([f["geom"].bounds for f in feats])
    if bb[:, 0].max() <= 180 and bb[:, 1].max() <= 90 and np.abs(bb).max() <= 180:
        sys.exit("[error] the reference coordinates look like degrees (geographic CRS). Export it in the projected CRS of the "
                 "pipeline (the damages file says EPSG:25832) with QGIS: Export > Save Features As.")
    from shapely.geometry import Polygon
    from shapely.validation import make_valid
    shp = _val_try_shapes(a.damages)
    if shp is not None:
        if not shp:
            sys.exit(f"[error] no usable damage in {a.damages}")
        n_in, skipped = len(shp), Counter()
        pipe = [dict(group=d["group"], geom=d["geom"], box=d["box"], num=d["num"], area=d["area"], length=d["length"], score=d["score"], src=d["src"])
                for d in shp]
        if getattr(a, "boxes", None):                  # detector boxes from the clean file (older crack_shapes.geojson has none)
            bdam, _n, _s = _map_read_damages(a.boxes)
            bybox = {d["num"]: Polygon(d["ring"]) for d in bdam}
            for p_, d in zip(pipe, shp):
                if p_["box"] is None and d["src"] == "crack_outline":
                    p_["box"] = bybox.get(d["num"])
        n_out = sum(1 for d in shp if d["src"] == "crack_outline")
        log(f"[validate] pipeline damages with the real crack outline: {n_out} of {len(shp)} (the others keep their box)")
    else:
        dam, n_in, skipped = _map_read_damages(a.damages)
        if not dam:
            sys.exit(f"[error] no usable damage in {a.damages}")
        pipe = []
        for d in dam:
            g = Polygon(d["ring"])
            pipe.append(dict(group=d["group"], geom=g if g.is_valid else make_valid(g), num=d["num"], area=d["area"],
                             length=d["length"], score=d["score"]))
    pb = np.array([p["geom"].bounds for p in pipe])
    if (bb[:, 0].min() > pb[:, 2].max() + 100 or bb[:, 2].max() < pb[:, 0].min() - 100 or
            bb[:, 1].min() > pb[:, 3].max() + 100 or bb[:, 3].max() < pb[:, 1].min() - 100):
        sys.exit(f"[error] the two layers do not overlap: reference x {bb[:, 0].min():.0f}..{bb[:, 2].max():.0f}, "
                 f"y {bb[:, 1].min():.0f}..{bb[:, 3].max():.0f}; pipeline x {pb[:, 0].min():.0f}..{pb[:, 2].max():.0f}, "
                 f"y {pb[:, 1].min():.0f}..{pb[:, 3].max():.0f}. Wrong CRS?")
    cmap = {}
    for tok in a.ref_map or []:
        if "=" not in tok:
            sys.exit(f"[error] --ref-map entries look like \"value=class\": {tok}")
        k, g = tok.rsplit("=", 1)
        cmap[k.strip().lower()] = g.strip()
    alias = {}
    for tok in a.merge_groups or []:
        if "=" not in tok:
            sys.exit(f"[error] --merge-groups entries look like \"linear+alligator=cracks\": {tok}")
        k, g = tok.rsplit("=", 1)
        for m in k.split("+"):
            alias[m.strip()] = g.strip()
    ref, rskip = [], Counter()
    for k, ft in enumerate(feats):
        val = str(ft["attrs"].get(a.ref_class_field, "")).strip() if a.ref_class_field else ""
        g = cmap.get(val.lower()) if a.ref_class_field else a.ref_group
        if g is None:
            rskip[val] += 1
            continue
        ref.append(dict(id=k, group=alias.get(g, g), geom=ft["geom"], area=ft["geom"].area, length=ft["geom"].length))
    for p in pipe:
        p["group"] = alias.get(p["group"], p["group"])
    groups = [alias.get(g, g) for g in (a.groups or v["groups"])]
    groups = list(dict.fromkeys(groups))
    if not ref:
        sys.exit(f"[error] no reference feature has a mapped class. Values seen: {dict(rskip)}")
    traj = load_traj(a.traj)
    if len(traj) < 2:
        sys.exit("[error] the trajectory needs at least 2 rows")
    txy, chain, names = _val_chainage(traj)
    tol, seg_m = _pick_val(a.tol_m, "tol_m"), _pick_val(a.seg_m, "seg_m")
    shifts = [float(x) for x in (a.chance_shifts if getattr(a, "chance_shifts", None) is not None else v["chance_shifts_m"]) if float(x) > 0]
    res = _val_compare(pipe, ref, txy, chain, names, groups, tol, seg_m, _pick_val(a.max_dist_m, "max_dist_m"),
                       _pick_val(a.boot, "boot_n"), v["boot_seed"], v["alpha"], shifts,
                       cover_pad=float(getattr(a, "cover_pad_m", None) if getattr(a, "cover_pad_m", None) is not None else v["cover_pad_m"]))
    res["seg_m"] = seg_m
    lrows, lsum = _val_length_cover(pipe, ref, groups, tol)
    res["length_cover"] = lsum
    info = [f"pipeline damages: {a.damages}  ({n_in} in the file, {sum(skipped.values())} unreadable)",
            f"reference: {a.reference}  ({len(feats)} features, {len(ref)} with a mapped class"
            + (f"; not mapped: {dict(rskip)}" if rskip else "") + ")",
            f"CRS of the reference: {crs[:100] if crs else 'unknown'}; the pipeline damages are in the CRS of the clean step",
            f"tolerance {tol} m, trajectory {len(traj)} panoramas, {chain[-1]:.0f} m long"]
    crit = dict(min_recall=_pick_val(a.min_recall, "min_recall"), min_precision=_pick_val(a.min_precision, "min_precision"),
                min_seg_f1=_pick_val(a.min_seg_f1, "min_seg_f1"))
    text = _val_summary_text(res, info, crit)
    with open(os.path.join(a.out_dir, "validate_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    rows = []
    for g, r in res["per_group"].items():
        for lvl, items in (("object", [("recall", r["recall"], 0), ("precision", r["precision"], 1), ("f1", r["f1"], 2)]),
                           ("segment", [("recall", r["seg_recall"], 0), ("precision", r["seg_precision"], 1),
                                        ("f1", r["seg_f1"], 2), ("kappa", r["seg_kappa"], 3)])):
            ci = r["ci_obj"] if lvl == "object" else r["ci_seg"]
            for m, val, k in items:
                rows.append(dict(group=g, level=lvl, metric=m, value=round(val, 4),
                                 lo=round(ci[k][0], 4) if ci else "", hi=round(ci[k][1], 4) if ci else ""))
    write_csv(os.path.join(a.out_dir, "validate_table.csv"), rows, ["group", "level", "metric", "value", "lo", "hi"])
    write_csv(os.path.join(a.out_dir, "validate_segments.csv"), res["segments"],
              ["group", "segment", "chain_from_m", "chain_to_m", "ref_n", "ref_found", "pipe_n", "pipe_supported",
               "covered", "ref_area_m2", "pipe_area_m2", "pipe_length_m"])
    write_csv(os.path.join(a.out_dir, "validate_ref_length.csv"), lrows, ["group", "ref_id", "axis_len_m", "covered_m", "fraction", "covered_outline_m"])
    write_csv(os.path.join(a.out_dir, "validate_chance.csv"),
              [dict(group=r["group"], shift_m=r["shift_m"], recall=round(r["recall"], 4), precision=round(r["precision"], 4),
                    f1=round(r["f1"], 4)) for r in res["chance"]], ["group", "shift_m", "recall", "precision", "f1"])
    write_csv(os.path.join(a.out_dir, "validate_ref_not_found.csv"), res["ref_miss"],
              ["group", "ref_id", "x", "y", "area_m2", "length_m", "nearest_pano", "chainage_m", "found_by_other_group", "inside_ai_box"])
    write_csv(os.path.join(a.out_dir, "validate_pipe_unsupported.csv"), res["pipe_unsup"],
              ["group", "num", "x", "y", "area_m2", "length_m", "score", "nearest_pano", "chainage_m", "ref_other_group"])
    if not getattr(a, "no_plot", False):
        try:
            maps = _val_plot(res, txy, a.out_dir, _pick_val(a.plot_row_m, "plot_row_m"), v["plot_dpi"], tol)
        except Exception as e:
            maps = []
            log(f"[plot] maps not drawn: {e}")
        if maps:
            log("maps: " + ", ".join(os.path.basename(m) for m in maps))
    log("\n" + text)
    log(f"\nwrote validate_summary.txt, validate_table.csv, validate_segments.csv, validate_ref_not_found.csv, "
        f"validate_pipe_unsupported.csv, validate_chance.csv in {a.out_dir}")
    return 0


def _pick_val(opt, key):
    return opt if opt is not None else CFG["validate"][key]


def register_validate(sub):
    p = sub.add_parser("validate", help="compare the pipeline damages with an expert reference layer (LiDAR360 shapefile)",
                       description=cmd_validate.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--damages", required=True, help="damages_clean.geojson / .csv, the clean folder, or crack_shapes.geojson (real crack outlines, from `crackshape`)")
    p.add_argument("--reference", required=True, help="expert layer: .shp (with .dbf) or .geojson, same CRS as the pipeline")
    p.add_argument("--traj", required=True, help="trajectory csv (chainage of the road segments)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ref-class-field", default=None, help="attribute of the reference that holds the damage type")
    p.add_argument("--ref-map", nargs="*", default=[], help='value=class pairs, e.g. "Crack=linear" "Pothole=pothole"')
    p.add_argument("--ref-group", default=None, help="class of every reference feature when it has no class field")
    p.add_argument("--merge-groups", nargs="*", default=[], help='e.g. "linear+alligator=cracks" (both sides)')
    p.add_argument("--groups", nargs="+", default=None, help="classes compared (default linear alligator pothole)")
    p.add_argument("--tol-m", type=float, default=None, help="touch distance, m (CFG 1.0)")
    p.add_argument("--max-dist-m", type=float, default=None, help="reference features farther than this from the trajectory are ignored (CFG 15)")
    p.add_argument("--seg-m", type=float, default=None, help="road segment length, m (CFG 10)")
    p.add_argument("--cover-pad-m", dest="cover_pad_m", type=float, default=None,
                   help="a road segment is scored at segment level only if a panorama lies within this distance of it "
                        "(CFG 3 m; a jump in the trajectory leaves segments with no images, which are not true negatives); -1 = score all")
    p.add_argument("--boot", type=int, default=None, help="bootstrap resamples (CFG 1000; 0 = no intervals)")
    p.add_argument("--chance-shifts", nargs="*", type=float, default=None,
                   help="chance control: move the pipeline layer along the road by +-these metres (default 5 10 20; 0 = off)")
    p.add_argument("--min-recall", type=float, default=None, help="criterion: object recall of every class (0 = none)")
    p.add_argument("--min-precision", type=float, default=None, help="criterion: object precision (0 = none)")
    p.add_argument("--min-seg-f1", type=float, default=None, help="criterion: segment F1 (0 = none)")
    p.add_argument("--boxes", default=None, help="clean folder / damages_clean.geojson: detector boxes of the outlined cracks "
                   "(only needed when crack_shapes.geojson was made without them); tells missed expert cracks inside a box from those outside")
    p.add_argument("--no-plot", action="store_true", help="do not draw the comparison maps (validate_map_overlay.png, validate_map_status.png)")
    p.add_argument("--plot-row-m", type=float, default=None, help="comparison maps: metres of road in one row (CFG 100)")
    p.set_defaults(func=cmd_validate)


# =====================================================================================================
# BLOCK 6d - `crackshape`: the REAL outline, length and width of every crack, inside the detector box.
# Prefix _cks_. Needs load_traj, cam_basis, to_pixels, box_to_ground, imread_u (b0 / b1), read_csv, write_csv, log.
# Why: the detector gives a box, and the box is much bigger than a diagonal crack. For the PCI (crack length, width) and
# for the validation (border against border) the crack itself is needed.
# How: for every crack damage of `clean`, a top-down picture of the road (metric grid, cell a few mm) is cut out of the
# panorama around the box, on the ground plane of the damage. A dark thin line detector (multi-scale Hessian, ridge
# strength as a robust z-score) + hysteresis finds the crack, a skeleton gives the length, the distance transform gives
# the width, the contour of the mask gives the outline (polygon in the world CRS).
# The thresholds are NOT tuned yet: they must be tuned on real data (look at the tiles) and the result validated.
# =====================================================================================================
CFG_ADD_CKS = {"crackshape": {
    "groups": ["linear", "alligator"],     # damage groups that get an outline
    "cell_m": 0.004,          # grid cell of the top-down picture (m). Cannot be finer than the panorama pixel (about 2-5 mm)
    "max_px": 1400,           # the picture is never bigger than this many cells per side (the cell grows instead)
    "margin_m": 0.30,         # picture margin around the detector box (m)
    "clip_m": 0.15,           # the crack is cut where it leaves the detector box by more than this (m)
    "follow_m": 0.0,          # >0: FOLLOW the crack beyond the box: a crack that touches the box (+ clip_m) is traced until it ends,
                              # at most this far (m) from the box. 0 = old behaviour (cut at the box). Unproven: look at the tiles.
    "bg_sigma_m": 0.08,       # brightness of the road is divided out with this blur (m)
    "method": "oriented",     # oriented = elongated line filters (best on coarse asphalt); hessian = small round filters
    "sw_m": [0.005, 0.010],   # oriented: half width of the line filter across the crack (m)
    "sl_m": 0.05,             # oriented: length scale along the crack (m): speckle averages out, a crack stays
    "nang": 16,               # oriented: number of directions
    "sigmas_m": [0.004, 0.007, 0.012],     # hessian method: line detector scales (m)
    "z_high": 7.0,            # a crack starts at a ridge strength above this (robust z-score inside the picture)
    "z_low": 3.5,             # ... and grows along pixels above this (hysteresis)
    "min_length_m": 0.30,     # shorter pieces are noise
    "paint_ratio": 1.45,      # cells brighter than this times the typical road brightness are paint (white lines): left out; 0 = off
    "paint_margin_m": 0.10,   # ... and this much around them (worn paint edges give false lines): cracks this close to paint are not reported
    "spur_m": 0.05,           # side spurs shorter than this are cut from the centre line (m)
    "band_m": 0.02,           # width and outline are measured this far (m) from the centre line
    "close_px": 2,            # gaps of this many cells are closed
    "simplify_px": 0.8,       # outline simplification (cells)
    "fallback_cam_height": 2.6,   # ground height below the camera when the locate file has no z (m)
    "tiles": True, "tile_px": 320, "tiles_per_row": 5, "tiles_per_png": 40,
}}


def _cks_key(name):
    """panorama name -> key for matching: no folder, no extension, no view tag (__yaw..), lower case."""
    st = pano_stem(str(name))
    m = TAG_RE.match(st)
    return (m.group(1) if m else st).strip().lower()


def _cks_cfg():
    return CFG["crackshape"]


# ---------------------------------------------------------------- picture of the ground
def _cks_patch(gray, cam, basis, zg, poly, cell, margin, max_px):
    """Top-down picture of the ground plane z = zg around the polygon (4 x 2 world xy), sampled from the equirectangular
    gray panorama. Returns dict(img float32, x0, y0, cell) or None when the picture would be empty."""
    H, W = gray.shape[:2]
    x0, y0 = poly.min(axis=0) - margin
    x1, y1 = poly.max(axis=0) + margin
    cell = max(cell, max(x1 - x0, y1 - y0) / max_px)
    nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    if nx < 8 or ny < 8:
        return None
    xs = x0 + (np.arange(nx) + 0.5) * cell
    ys = y0 + (np.arange(ny) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)
    d = np.stack([gx - cam[0], gy - cam[1], np.full_like(gx, zg - cam[2])], axis=-1).reshape(-1, 3)
    px, py = to_pixels(d, basis, W, H)
    mx = px.reshape(ny, nx).astype(np.float32)
    my = py.reshape(ny, nx).astype(np.float32)
    img = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
    return dict(img=img, x0=float(x0), y0=float(y0), cell=float(cell), mx=mx, my=my)


def _cks_road_patch(road, pt, W, H):
    """road mask picture (255 road / 0 not road / 128 not seen; any size) sampled on the same grid as the patch:
    returns a 0/1 array (1 = road)."""
    h, w = road.shape[:2]
    mx = pt["mx"] * (w / float(W))
    my = pt["my"] * (h / float(H))
    r = cv2.remap(road, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
    return (r > 200).astype(np.uint8)


def _cks_paint(img, cell, inside, ratio, margin_m):
    """0/1 picture of white paint (and a margin around it): brighter than ratio x the typical brightness of the box."""
    if ratio <= 0:
        return np.zeros(img.shape, np.uint8)
    b = cv2.GaussianBlur(img, (0, 0), max(0.03 / cell, 1.0))
    ref = float(np.median(b[inside > 0])) if (inside > 0).any() else float(np.median(b))
    paint = (b > ref * ratio).astype(np.uint8)
    k = max(1, int(round(margin_m / cell)))
    return cv2.dilate(paint, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))


# ---------------------------------------------------------------- dark thin line detector
_CKS_KERNELS = {}


def _cks_oriented(g, cell, sw_list, sl_m, nang):
    """dark line strength with elongated steerable filters: across the line the negative second derivative of a gaussian,
    along the line a long gaussian; the maximum over nang directions. Asphalt speckle is short and random, so it
    averages out; a crack is long and continuous, so it stays. g = normalised log brightness (dark < 0)."""
    best = np.zeros_like(g)
    sl = max(sl_m / cell, 3.0)
    half = int(3 * sl)
    for sw_m in sw_list:
        sw = max(sw_m / cell, 0.9)
        key = (round(sw, 3), round(sl, 3), nang)
        if key not in _CKS_KERNELS:
            yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
            ks = []
            for k in range(nang):
                th = np.pi * k / nang
                u = xx * np.cos(th) + yy * np.sin(th)
                v = -xx * np.sin(th) + yy * np.cos(th)
                ker = (1 - v ** 2 / sw ** 2) * np.exp(-v ** 2 / (2 * sw ** 2)) * np.exp(-u ** 2 / (2 * sl ** 2))
                ker = ker - ker.mean()
                ks.append((ker / np.abs(ker).sum()).astype(np.float32))
            _CKS_KERNELS[key] = ks
        for ker in _CKS_KERNELS[key]:
            best = np.maximum(best, cv2.filter2D(-g, cv2.CV_32F, ker, borderType=cv2.BORDER_REFLECT))
    return best


def _cks_ridge(img, cell, bg_sigma_m, sigmas_m, excl=None, method="hessian", sw_m=(0.005, 0.010), sl_m=0.05, nang=16):
    """line strength (dark thin lines) of a gray picture: log brightness relative to the local road brightness, Hessian
    at several scales, strength = largest eigenvalue minus |smallest| (a blob gives 0, a line gives its contrast).
    excl = 0/1 picture of cells that must not count (white paint, not road): the road brightness is measured without
    them and they are set to the road brightness, so their edges do not make false lines."""
    g = np.log(img.astype(np.float32) + 8.0)
    sg = max(bg_sigma_m / cell, 2.0)
    if excl is not None and excl.any():
        w = (1 - excl).astype(np.float32)
        num = cv2.GaussianBlur(g * w, (0, 0), sg)
        den = cv2.GaussianBlur(w, (0, 0), sg)
        bg = num / np.maximum(den, 1e-3)
        g = g - bg
        g[excl > 0] = 0.0
    else:
        g = g - cv2.GaussianBlur(g, (0, 0), sg)
    if method == "oriented":
        return _cks_oriented(g, cell, sw_m, sl_m, nang), g
    best = np.zeros_like(g)
    for sm in sigmas_m:
        s = max(sm / cell, 0.8)
        b = cv2.GaussianBlur(g, (0, 0), s)
        ixx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3)
        iyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
        ixy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3) / 4.0
        tr = (ixx + iyy) / 2
        disc = np.sqrt(((ixx - iyy) / 2) ** 2 + ixy ** 2)
        l1, l2 = tr + disc, tr - disc
        r = np.maximum(l1 - np.abs(l2), 0.0) * s * s
        best = np.maximum(best, r)
    return best, g


def _cks_zscore(r, valid=None):
    """robust z-score of the ridge strength inside the picture (median / MAD), over the valid cells only."""
    v = r[valid > 0] if valid is not None and (valid > 0).sum() > 100 else r.ravel()
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return (r - med) / max(mad, 1e-6)


def _cks_hysteresis(z, z_low, z_high):
    low = (z > z_low).astype(np.uint8)
    n, lab = cv2.connectedComponents(low, connectivity=8)
    if n <= 1:
        return np.zeros_like(low)
    hi = np.unique(lab[(z > z_high) & (lab > 0)])
    return np.isin(lab, hi[hi > 0]).astype(np.uint8)


# ---------------------------------------------------------------- skeleton, length, width
def _cks_skeleton(mask):
    """thin line (1 cell wide) of a 0/1 mask. skimage when it is installed, else Zhang-Suen (numpy)."""
    try:
        from skimage.morphology import skeletonize
        return skeletonize(mask > 0).astype(np.uint8)
    except ImportError:
        pass
    im = np.pad((mask > 0).astype(np.uint8), 1)
    for _ in range(300):
        changed = False
        for step in (0, 1):
            p = im
            P2, P3, P4, P5 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:]
            P6, P7, P8, P9 = p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]
            c = im[1:-1, 1:-1]
            nb = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            tr = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.uint8) for k in range(8))
            if step == 0:
                cond = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                cond = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            rm = (c == 1) & (nb >= 2) & (nb <= 6) & (tr == 1) & cond
            if rm.any():
                im[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            break
    return im[1:-1, 1:-1]


def _cks_prune(sk, n):
    """cut spurs shorter than n cells from a skeleton: remove the end points n times, then let the main line grow back
    from its own end points along the old skeleton (a spur is attached to the middle of a line, so it does not grow back)."""
    sk = (sk > 0).astype(np.uint8)
    if n <= 0 or not sk.any():
        return sk
    k = np.ones((3, 3), np.float32)
    def ends(a):
        nb = cv2.filter2D(a.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT) - a
        return (a > 0) & (nb <= 1.01)
    core = sk.copy()
    for _ in range(n):
        e = ends(core)
        if not e.any():
            break
        core[e] = 0
    if not core.any():
        return sk                                   # a short isolated line: nothing to prune
    grow = ends(core).astype(np.uint8)
    out = core.copy()
    for _ in range(n):
        new = (cv2.dilate(grow, np.ones((3, 3), np.uint8)) > 0) & (sk > 0) & (out == 0)
        if not new.any():
            break
        out[new] = 1
        grow = new.astype(np.uint8)
    return out


def _cks_length(sk, cell):
    """length of a skeleton (m): 1 per straight step, sqrt 2 per diagonal step (a diagonal is counted only when the two
    cells beside it are empty, so a staircase is not counted twice)."""
    s = sk > 0
    h = (s[:, :-1] & s[:, 1:]).sum()
    v = (s[:-1, :] & s[1:, :]).sum()
    d1 = (s[:-1, :-1] & s[1:, 1:] & ~s[:-1, 1:] & ~s[1:, :-1]).sum()
    d2 = (s[:-1, 1:] & s[1:, :-1] & ~s[:-1, :-1] & ~s[1:, 1:]).sum()
    return float((h + v + math.sqrt(2.0) * (d1 + d2)) * cell)


def _cks_tighten(mask, sk, gn, cell, band_m):
    """the ridge mask is wider than the crack (the detector smooths). The crack is taken as the cells near the centre line
    that are darker than half of the typical darkness on the centre line (half-depth width). Returns the new 0/1 mask."""
    rb = max(2, int(math.ceil(band_m / cell)))
    band = cv2.dilate(sk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rb + 1, 2 * rb + 1)))
    gs = cv2.GaussianBlur(gn, (0, 0), 0.7)
    dep = float(np.median(gs[sk > 0]))
    if dep >= 0:
        return mask
    hm = ((gs < 0.5 * dep) & (band > 0)).astype(np.uint8)
    hm = cv2.morphologyEx(hm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(hm, connectivity=8)       # keep what touches the old centre line
    touch = np.unique(lab[sk > 0])
    out = np.isin(lab, touch[touch > 0]).astype(np.uint8)
    return out if out.any() else mask


def _cks_widths(mask, sk, cell):
    """crack width (mm) along the skeleton from the distance transform: mean, 90th percentile, max."""
    dt = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    w = (2.0 * dt[sk > 0] - 1.0)
    w = np.maximum(w, 1.0) * cell * 1000.0
    if w.size == 0:
        return 0.0, 0.0, 0.0
    return float(w.mean()), float(np.percentile(w, 90)), float(w.max())


def _cks_outline(mask, x0, y0, cell, simplify_px):
    """mask -> shapely (Multi)Polygon in world xy; holes kept (alligator cells)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    cs, hier = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    hier = hier[0]
    def world(c):
        c = c.reshape(-1, 2).astype(float)
        return [(x0 + (u + 0.5) * cell, y0 + (v + 0.5) * cell) for u, v in c]
    polys = []
    for i, c in enumerate(cs):
        if hier[i][3] != -1 or len(c) < 3:
            continue
        holes = []
        k = hier[i][2]
        while k != -1:
            if len(cs[k]) >= 3:
                holes.append(world(cs[k]))
            k = hier[k][0]
        p = Polygon(world(c), holes)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty:
            polys.append(p.buffer(cell * 0.5, join_style=2))      # contours run through cell centres: grow half a cell
    if not polys:
        return None
    g = unary_union(polys)
    return g.simplify(simplify_px * cell) if simplify_px > 0 else g


# ---------------------------------------------------------------- one damage
def _cks_one(gray, cam, basis, zg, box_poly, cfg, dist_m, road=None):
    """returns (status, info dict). box_poly = ground polygon of the detector box (4 x 2)."""
    from shapely.geometry import Polygon
    follow = float(cfg.get("follow_m", 0.0) or 0.0)
    margin = max(cfg["margin_m"], follow + 0.3) if follow > 0 else cfg["margin_m"]
    pt = _cks_patch(gray, cam, basis, zg, box_poly, cfg["cell_m"], margin, cfg["max_px"])
    if pt is None:
        return "patch_too_small", {}
    cell = pt["cell"]
    ny, nx = pt["img"].shape

    def _fill(dist_m):
        ring_ = np.array(Polygon(box_poly).buffer(dist_m, join_style=2).exterior.coords)
        pix_ = np.stack([(ring_[:, 0] - pt["x0"]) / cell - 0.5, (ring_[:, 1] - pt["y0"]) / cell - 0.5], axis=1)
        out_ = np.zeros((ny, nx), np.uint8)
        cv2.fillPoly(out_, [np.round(pix_).astype(np.int32)], 1)
        return out_
    core = _fill(cfg["clip_m"])                       # the box (+ clip_m): where a crack must start
    inside = _fill(max(cfg["clip_m"], follow)) if follow > 0 else core     # where the crack may be followed to
    paint = _cks_paint(pt["img"], cell, core, cfg["paint_ratio"], cfg["paint_margin_m"])
    excl = paint.copy()
    base_road = 1.0
    if road is not None:
        rp = _cks_road_patch(road, pt, gray.shape[1], gray.shape[0])
        excl = excl | (1 - rp)
        base_road = float(rp[core > 0].mean()) if (core > 0).any() else 1.0
    r, gn = _cks_ridge(pt["img"], cell, cfg["bg_sigma_m"], cfg["sigmas_m"], excl, cfg["method"], cfg["sw_m"], cfg["sl_m"],
                       cfg["nang"])
    z = _cks_zscore(r, 1 - excl)
    m = _cks_hysteresis(z, cfg["z_low"], cfg["z_high"])
    m = m & inside & (1 - excl)
    if cfg["close_px"] > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg["close_px"] + 1, 2 * cfg["close_px"] + 1))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k) & inside & (1 - excl)
    if follow > 0:                                    # keep only what is connected to the part inside the box (+ clip_m)
        n0, lab0 = cv2.connectedComponents(m, connectivity=8)
        ids0 = np.unique(lab0[core > 0])
        m = np.isin(lab0, ids0[ids0 > 0]).astype(m.dtype)
    # drop pieces whose centre line is shorter than min_length_m
    n, lab = cv2.connectedComponents(m, connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        comp = (lab == i).astype(np.uint8)
        if _cks_length(_cks_prune(_cks_skeleton(comp), int(round(cfg["spur_m"] / cell))), cell) >= cfg["min_length_m"]:
            keep |= comp
    res_mm = dist_m * 2 * math.pi / gray.shape[1] * 1000.0 if dist_m == dist_m else float("nan")
    base = dict(patch=pt, z=z, cell=cell, res_mm=res_mm, box_inside=inside, road_frac=base_road,
                paint_frac=float((paint[inside > 0] > 0).mean()) if (inside > 0).any() else 0.0)
    if not keep.any():
        base["mask"] = keep
        base["z_peak"] = float(z[inside > 0].max()) if (inside > 0).any() else 0.0
        return "no_crack_found", base
    sk = _cks_prune(_cks_skeleton(keep), int(round(cfg["spur_m"] / cell)))
    keep = _cks_tighten(keep, sk, gn, cell, cfg["band_m"]) & (1 - excl)
    sk = _cks_prune(_cks_skeleton(keep), int(round(cfg["spur_m"] / cell)))      # length from the crack as it is really dark
    wm, w90, wx = _cks_widths(keep, sk, cell)
    geom = _cks_outline(keep, pt["x0"], pt["y0"], cell, cfg["simplify_px"])
    if geom is None or geom.is_empty:
        base["mask"] = keep
        return "no_crack_found", base
    base.update(mask=keep, skel=sk, geom=geom, length_m=_cks_length(sk, cell), w_mean=wm, w_p90=w90, w_max=wx,
                z_peak=float(z[keep > 0].max()), n_parts=int(len(getattr(geom, "geoms", [geom]))))
    return "crack", base


# ---------------------------------------------------------------- tiles for the eye
# tile colours (BGR): the detector box in bright yellow, the crack in bright magenta
_CKS_BOX_COLOR = (0, 255, 255)
_CKS_CRACK_COLOR = (255, 0, 255)


def _cks_tile(info, box_poly, label, tpx):
    """one tile: the road picture, the detector box (yellow, 2 px) and the found crack (magenta, thickened so that it
    is still visible after the picture is made smaller). Lines are drawn AFTER the resize."""
    pt = info["patch"]
    img = pt["img"]
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    g8 = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    h, w = g8.shape[:2]
    s = tpx / max(h, w)
    nw, nh = max(int(w * s), 1), max(int(h * s), 1)
    rgb = cv2.cvtColor(cv2.resize(g8, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    m = info.get("mask")
    if m is not None and m.any():
        ms = cv2.resize(m.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA) > 0.02     # any coverage counts
        ms = cv2.dilate(ms.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        rgb[ms] = _CKS_CRACK_COLOR
    pix = np.stack([(box_poly[:, 0] - pt["x0"]) / pt["cell"] - 0.5, (box_poly[:, 1] - pt["y0"]) / pt["cell"] - 0.5], axis=1) * s
    cv2.polylines(rgb, [np.round(pix).astype(np.int32)], True, _CKS_BOX_COLOR, 2, cv2.LINE_AA)
    out = np.zeros((tpx + 20, tpx, 3), np.uint8)
    out[20:20 + rgb.shape[0], :rgb.shape[1]] = rgb
    cv2.putText(out, label, (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _cks_write_tiles(tiles, out_dir, cfg):
    if not tiles:
        return []
    per, row = cfg["tiles_per_png"], cfg["tiles_per_row"]
    names = []
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        rows = []
        for r in range(0, len(chunk), row):
            line = chunk[r:r + row]
            while len(line) < row:
                line.append(np.zeros_like(chunk[0]))
            rows.append(np.hstack(line))
        sheet = np.vstack(rows)
        nm = f"crackshape_tiles_{k // per + 1:02d}.png"
        imwrite_u(os.path.join(out_dir, nm), sheet)
        names.append(nm)
    return names


# ---------------------------------------------------------------- command
def cmd_crackshape(a):
    """crackshape - real outline, length and width of every crack inside its detector box.
    READS  the clean folder (damages_clean.csv + damages_clean.geojson), combined.csv (the panorama box of each det_id),
           the trajectory csv, the panorama folder, and optionally the locate csv (ground height z of each det_id).
    For every crack damage (groups linear, alligator) a top-down picture of the road is cut out of the best panorama, the
    crack is found (dark thin line detector), its centre line length, width (mm) and outline (polygon) are measured.
    WRITES <out-dir>\\crack_shapes.geojson (same layout as damages_clean.geojson: use it as --damages of `validate`, and
    in the maps; cracks with an outline have geom_source crack_outline, all others keep their box: geom_source box),
    crack_shapes.csv (one row per damage with the status), crack_shapes_summary.txt (counts), crackshape_tiles_NN.png
    (the picture with the detector box in yellow and the found crack in magenta: LOOK at them before using the numbers).
    Thresholds (z_high, z_low, scales) are not tuned yet: tune on real data, then validate against the expert layer.
    Example: python damage_pipeline.py crackshape --damages D:\\run\\clean --combined D:\\run\\combined.csv --traj D:\\run\\traj.csv --pano-dir D:\\panos --locate D:\\run\\locate_positions.csv --out-dir D:\\run\\crackshape"""
    cfg = dict(_cks_cfg())
    for k_, v_ in (("z_high", a.z_high), ("z_low", a.z_low), ("min_length_m", a.min_length_m), ("paint_ratio", a.paint_ratio), ("method", a.method), ("paint_margin_m", a.paint_margin_m),
                     ("follow_m", getattr(a, "follow_m", None)), ("margin_m", getattr(a, "margin_m", None)), ("clip_m", getattr(a, "clip_m", None))):
        if v_ is not None:
            cfg[k_] = v_
    log(f"[crackshape] z_high {cfg['z_high']}, z_low {cfg['z_low']}, min length {cfg['min_length_m']} m, "
        f"paint ratio {cfg['paint_ratio']}, method {cfg['method']}, road mask {a.road_mask_dir or 'off'}, "
        f"follow {cfg['follow_m']} m, margin {cfg['margin_m']} m, clip {cfg['clip_m']} m")
    ensure_dir(a.out_dir)
    cdir = a.damages if os.path.isdir(a.damages) else os.path.dirname(os.path.abspath(a.damages))
    cpath, gpath = os.path.join(cdir, "damages_clean.csv"), os.path.join(cdir, "damages_clean.geojson")
    for p_ in (cpath, gpath, a.combined, a.traj):
        if not os.path.exists(p_):
            sys.exit(f"[error] not found: {p_}")
    if not os.path.isdir(a.pano_dir):
        sys.exit(f"[error] panorama folder not found: {a.pano_dir}")
    groups = list(a.groups or cfg["groups"])
    clean = read_csv(cpath)
    with open(gpath, encoding="utf-8-sig") as f:
        fc = json.load(f)
    feats = fc.get("features", [])
    by_num = {}
    for ft in feats:
        by_num[str(ft.get("properties", {}).get("num"))] = ft
    comb = {r.get("det_id"): r for r in read_csv(a.combined)}
    traj = {}
    for t in load_traj(a.traj):                    # names are matched without folder and extension (jpg / jpeg / none)
        traj[_cks_key(t["name"])] = t
    zloc = {}
    if a.locate:
        if not os.path.exists(a.locate):
            sys.exit(f"[error] not found: {a.locate}")
        for r in read_csv(a.locate):
            try:
                zloc[r.get("det_id")] = float(r.get("z"))
            except (TypeError, ValueError):
                pass
    todo = [r for r in clean if (r.get("group") or "").strip() in groups]
    if a.limit:
        todo = todo[:a.limit]
    todo.sort(key=lambda r: r.get("pano", ""))
    log(f"{len(clean)} clean damages, {len(todo)} in the groups {groups}")
    st = Counter()
    rows, results, tiles = {}, {}, []
    cur_name, cur_gray = None, None
    cur_road = (None, None)
    for r in todo:
        num, did = str(r.get("num")), r.get("det_id")
        row = dict(num=num, det_id=did, group=r.get("group"), status="", box_length_m=r.get("length_m", ""))
        rows[num] = row
        cr = comb.get(did)
        if cr is None:
            row["status"] = "no_combined_row"; st[row["status"]] += 1; continue
        pano = cr.get("pano_image") or r.get("pano") or ""
        tj = traj.get(_cks_key(pano)) or traj.get(_cks_key(r.get("pano") or ""))
        if tj is None:
            row["status"] = "no_trajectory_row"; st[row["status"]] += 1
            if st[row["status"]] == 1:
                log(f"[crackshape] no trajectory row for panorama '{pano}' (first case). Trajectory names look like "
                    f"'{next(iter(traj), '')}'")
            continue
        pfile = tj["name"]
        if cur_name != pfile:
            cur_gray = imread_u(os.path.join(a.pano_dir, pfile), cv2.IMREAD_GRAYSCALE)
            if cur_gray is None:                      # same name with another extension in the folder
                alt = glob.glob(os.path.join(glob.escape(a.pano_dir), glob.escape(pano_stem(pfile)) + ".*"))
                cur_gray = imread_u(alt[0], cv2.IMREAD_GRAYSCALE) if alt else None
            cur_name = pfile
        if cur_gray is None:
            row["status"] = "panorama_unreadable"; st[row["status"]] += 1; continue
        try:
            box = [float(cr[k]) for k in ("pano_x1", "pano_y1", "pano_x2", "pano_y2")]
        except (TypeError, ValueError, KeyError):
            row["status"] = "no_box"; st[row["status"]] += 1; continue
        H, W = cur_gray.shape[:2]
        if did in zloc:
            zg, zsrc = zloc[did], "locate"
        else:
            zg, zsrc = float(tj["c"][2]) - cfg["fallback_cam_height"], "camera_height"
        basis = cam_basis(tj["f"], tj["u"])
        poly = box_to_ground(box, tj["c"], tj["f"], tj["u"], zg, W, H)
        if poly is None:
            row["status"] = "box_not_on_ground"; st[row["status"]] += 1; continue
        dist = float(np.hypot(*(poly.mean(axis=0) - tj["c"][:2])))
        road = None
        if a.road_mask_dir:
            if cur_road[0] != pfile:
                rp_ = os.path.join(a.road_mask_dir, pano_stem(pfile) + "_road.png")
                cur_road = (pfile, imread_u(rp_, cv2.IMREAD_GRAYSCALE) if os.path.exists(rp_) else None)
            road = cur_road[1]
            if road is None:
                st["no_road_mask (box kept without road filter)"] += 1
        status, info = _cks_one(cur_gray, tj["c"], basis, zg, poly, cfg, dist, road)
        row.update(status=status, z_source=zsrc, res_mm=round(info.get("res_mm", float("nan")), 1),
                   z_peak=round(info.get("z_peak", 0.0), 1))
        st[status] += 1
        if status == "crack":
            row.update(length_m=round(info["length_m"], 3), width_mean_mm=round(info["w_mean"], 1),
                       width_p90_mm=round(info["w_p90"], 1), width_max_mm=round(info["w_max"], 1),
                       n_parts=info["n_parts"], area_m2=round(info["geom"].area, 4))
            results[num] = info["geom"]
            rows[num]["_len"], rows[num]["_wm"] = info["length_m"], info["w_mean"]
        if cfg["tiles"] and "patch" in info:
            lab = f"#{num} {status[:5]} " + (f"{info['length_m']:.2f}m {info['w_mean']:.0f}mm" if status == "crack" else f"z{info.get('z_peak', 0):.0f}")
            if info.get("paint_frac", 0) > 0.05:
                lab += f" paint{info['paint_frac'] * 100:.0f}%"
            if info.get("road_frac", 1.0) < 0.95:
                lab += f" road{info['road_frac'] * 100:.0f}%"
            tiles.append(_cks_tile(info, poly, lab, cfg["tile_px"]))
    # geojson: all damages, outline where found, box elsewhere
    out_feats = []
    for ft in feats:
        pr = dict(ft.get("properties") or {})
        num = str(pr.get("num"))
        g = results.get(num)
        if g is not None:
            gj = json.loads(json.dumps(g.__geo_interface__))
            try:
                pr["box_ring"] = [[round(float(x_), 3), round(float(y_), 3)] for x_, y_ in ft["geometry"]["coordinates"][0]]
            except (KeyError, TypeError, ValueError, IndexError):
                pass
            pr.update(geom_source="crack_outline", box_length_m=pr.get("length_m"), box_area_m2=pr.get("area_m2"),
                      length_m=round(rows[num]["_len"], 3), width_mean_mm=round(rows[num]["_wm"], 1), area_m2=round(g.area, 4))
            out_feats.append({"type": "Feature", "geometry": gj, "properties": pr})
        else:
            pr["geom_source"] = "box"
            out_feats.append({"type": "Feature", "geometry": ft.get("geometry"), "properties": pr})
    outfc = {"type": "FeatureCollection", "crackshape": True, "features": out_feats}
    if "crs" in fc:
        outfc["crs"] = fc["crs"]
    with open(os.path.join(a.out_dir, "crack_shapes.geojson"), "w") as f:
        json.dump(outfc, f)
    cols = ["num", "det_id", "group", "status", "box_length_m", "length_m", "width_mean_mm", "width_p90_mm", "width_max_mm",
            "n_parts", "area_m2", "z_peak", "res_mm", "z_source"]
    write_csv(os.path.join(a.out_dir, "crack_shapes.csv"), list(rows.values()), cols)
    names = _cks_write_tiles(tiles, a.out_dir, cfg) if cfg["tiles"] else []
    n_ok = st.get("crack", 0)
    steps = [("crack damages to process", len(todo))]
    left = len(todo)
    for k in ("no_combined_row", "no_trajectory_row", "panorama_unreadable", "no_box", "box_not_on_ground", "patch_too_small",
              "no_crack_found"):
        if st.get(k):
            left -= st[k]
            steps.append((f"after removing {k}", left))
    text = funnel_print("CRACK SHAPES (outline found inside the detector box)", steps)
    lens = [r["_len"] for r in rows.values() if "_len" in r]
    extra = ["", f"outline found for {n_ok} of {len(todo)} damages; the others keep their box (geom_source = box)."]
    if lens:
        extra.append(f"crack length (centre line): sum {sum(lens):.1f} m, median {float(np.median(lens)):.2f} m; "
                     f"width mean of the means {float(np.mean([r['_wm'] for r in rows.values() if '_wm' in r])):.1f} mm")
    extra.append("Widths below about twice the panorama pixel (column res_mm) are not reliable.")
    extra.append("Thresholds z_high / z_low are untuned: look at the tiles (" + (", ".join(names) if names else "none") + ").")
    with open(os.path.join(a.out_dir, "crack_shapes_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n" + "\n".join(extra) + "\n")
    log("\n".join(extra))
    log(f"\nwrote crack_shapes.geojson, crack_shapes.csv, crack_shapes_summary.txt in {a.out_dir}")
    return 0


def register_crackshape(sub):
    p = sub.add_parser("crackshape", help="real outline, length and width of every crack inside its detector box",
                       description=cmd_crackshape.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--damages", required=True, help="the clean folder (damages_clean.csv + .geojson)")
    p.add_argument("--combined", required=True, help="combined.csv (panorama box of every det_id)")
    p.add_argument("--traj", required=True, help="trajectory csv")
    p.add_argument("--pano-dir", required=True, help="folder with the panoramas")
    p.add_argument("--locate", default=None, help="locate csv with the ground height z per det_id (else camera height - 2.6 m)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--groups", nargs="+", default=None, help="damage groups that get an outline (default linear alligator)")
    p.add_argument("--limit", type=int, default=0, help="only the first N damages (a quick look)")
    p.add_argument("--road-mask-dir", default=None, help="folder of <pano>_road.png (from `masks`): cracks are kept on the road only (no cars, kerbs)")
    p.add_argument("--z-high", type=float, default=None, help="a crack starts above this ridge z-score (CFG 8)")
    p.add_argument("--z-low", type=float, default=None, help="and grows along cells above this (CFG 3.5)")
    p.add_argument("--min-length-m", type=float, default=None, help="shortest crack piece kept (CFG 0.30 m)")
    p.add_argument("--follow-m", type=float, default=None,
                   help="follow a crack beyond its detector box until it ends, at most this far from the box, m (CFG 0 = cut at the box)")
    p.add_argument("--margin-m", type=float, default=None, help="picture margin around the box, m (CFG 0.30; follow mode makes it at least follow + 0.3)")
    p.add_argument("--clip-m", type=float, default=None, help="the crack must touch the box + this margin, m (CFG 0.15)")
    p.add_argument("--paint-margin-m", type=float, default=None, help="no crack is reported closer than this to white paint, m (CFG 0.10)")
    p.add_argument("--method", choices=["oriented", "hessian"], default=None, help="line detector (CFG oriented)")
    p.add_argument("--paint-ratio", type=float, default=None, help="paint = brighter than this x road brightness; 0 = off (CFG 1.45)")
    p.set_defaults(func=cmd_crackshape)


# =====================================================================================================
# extra CFG keys that the blocks above declared (CFG_ADD_*): merged into CFG without overriding anything
# =====================================================================================================
def _merge_cfg_add():
    for _name in sorted(k for k in globals() if k.startswith("CFG_ADD")):
        for sec, kv in globals()[_name].items():
            dst = CFG.setdefault(sec, {})
            for key, val in kv.items():
                dst.setdefault(key, val)


_merge_cfg_add()


# =====================================================================================================
# BLOCK 7 - run-all: the whole chain for one street / section, step by step, with restart
#   cut -> detect -> masks -> merge -> locate (positions) -> locate (pothole dip) -> clean
# Each step runs the same code as the single command (it calls main() with the right options), writes
# <run-dir>/step_<name>.done when it finished, and is skipped next time unless --redo. Fix a problem,
# run the same command again, and only the unfinished steps run.
# =====================================================================================================
_RUN_STEPS = ["cut", "detect", "masks", "merge", "locate_positions", "locate_potholes", "clean", "crackshape", "damage_map", "validate"]


def cmd_run_all(a):
    """--pano-size W H: this run only (CFG pano_w / pano_h are put back when the run ends, also after an error)"""
    old = (CFG["pano_w"], CFG["pano_h"])
    if getattr(a, "pano_size", None):
        CFG["pano_w"], CFG["pano_h"] = int(a.pano_size[0]), int(a.pano_size[1])
        log(f"[note] panorama size for this run: {CFG['pano_w']}x{CFG['pano_h']} (the camera's own size is {old[0]}x{old[1]}); "
            f"a smaller panorama has fewer pixels per crack: report this run separately from full-size sections")
    try:
        return _cmd_run_all(a)
    finally:
        CFG["pano_w"], CFG["pano_h"] = old


def _cmd_run_all(a):
    run = ensure_dir(a.run_dir)
    p = lambda *x: os.path.join(run, *x)
    use_masks = not a.no_masks
    cloud = (["--cloud"] + a.cloud if a.cloud else []) + (["--cloud-dir"] + a.cloud_dir if a.cloud_dir else [])
    if not cloud:
        sys.exit("run-all needs the ground cloud: --cloud <files> or --cloud-dir <folder>")
    if use_masks and not (a.package_root and a.config) and not a.skip_masks_ok:
        sys.exit("the road masks need --package-root and --config (Grounded-SAM of the sibling project). "
                 "Add them, or use --no-masks to run without road masks (not recommended).")

    if not use_masks and not a.road_mask:
        # `clean` refuses to run without a road filter: say so now, not after cut / detect / merge / locate
        sys.exit("--no-masks needs --road-mask (LiDAR road mask npz): `clean` must have a road filter.")

    plan = {
        "cut": ["cut", "--pano-dir", a.pano_dir, "--out-dir", p("crops")],
        "detect": ["detect", "--weights", a.weights, "--crops-dir", p("crops"), "--out-dir", p("yolo")],
        "masks": ["masks", "--crops-dir", p("crops"), "--out-dir", p("road_masks"), "--pano-dir", a.pano_dir,
                  "--package-root", a.package_root or "", "--config", a.config or "", "--preview", str(a.preview)]
                 + (["--vehicle-mask", a.vehicle_mask] if a.vehicle_mask else [])
                 + (["--cobble-ring", str(a.cobble_ring)] if a.cobble_ring is not None else []),
        "merge": ["merge", "--labels", p("yolo", "labels"), "--classes", p("yolo", "classes.txt"),
                  "--out", p("combined.csv"), "--rejected-out", p("rejected.csv")]
                 + (["--road-mask-dir", p("road_masks")] if use_masks else []),
        "locate_positions": ["locate", "--dets", p("combined.csv"), "--traj", a.traj] + cloud
                            + (["--ground-class", str(a.ground_class)] if a.ground_class is not None else [])
                            + ["--classes", "Cracks", "Potholes", "Manholes", "--positions-only",
                               "--out-dir", p("locate_all"), "--out-name", "locate_all.csv"],
        "locate_potholes": ["locate", "--dets", p("combined.csv"), "--traj", a.traj] + cloud
                           + (["--ground-class", str(a.ground_class)] if a.ground_class is not None else [])
                           + ["--classes", "Potholes", "--out-dir", p("locate_potholes")],
        "clean": ["clean", "--combined", p("combined.csv"), "--locate", p("locate_all", "locate_all.csv"),
                  "--traj", a.traj, "--out-dir", p("clean"), "--pano-dir", a.pano_dir]
                 + (["--pano-road-dir", p("road_masks")] if use_masks else [])
                 + (["--road-mask", a.road_mask] if a.road_mask else [])
                 + (["--gallery"] if a.gallery else []) + (["--draw"] if a.draw else [])
                 + (["--no-tint"] if a.no_tint else [])
                 + (["--merge-mode", a.merge_mode] if a.merge_mode else []),
    }
    if a.full:              # one command for a whole new section: greedy merge, outlines, map of the damages, validation
        a.crackshape = not a.no_outlines
        a.merge_mode = a.merge_mode or "greedy"
        plan["clean"] += ["--merge-mode", a.merge_mode] if "--merge-mode" not in plan["clean"] else []
        plan["damage_map"] = ["damage-map", "--damages", p("clean"), *cloud, "--traj", a.traj, "--style", "schematic-light",
                              "--title", a.title or os.path.basename(os.path.normpath(run)), "--no-tiles", "--no-numbers",
                              "--out-dir", p("damage_map")] \
                            + ([] if a.map_all_ground else ["--main-road"]) \
                            + (["--main-halfwidth", str(a.map_halfwidth if a.map_halfwidth else 5.0)] if not a.map_all_ground else [])
    if a.crackshape:        # real crack outline inside every detector box (needs the panoramas, the locate csv, the masks)
        plan["crackshape"] = ["crackshape", "--damages", p("clean", "damages_clean.csv"), "--combined", p("combined.csv"),
                              "--traj", a.traj, "--pano-dir", a.pano_dir,
                              "--locate", p("locate_all", "locate_all.csv"), "--out-dir", p("crackshape")] \
                             + (["--road-mask-dir", p("road_masks")] if use_masks else [])
    if a.reference:         # validation against the expert layer (settings of the protocol; change them only for all sections)
        outl = os.path.join(run, "crackshape", "crack_shapes.geojson")
        plan["validate"] = ["validate", "--damages", outl if a.crackshape else p("clean", "damages_clean.geojson"), "--traj", a.traj,
                            "--reference", a.reference, "--ref-class-field", a.ref_class_field, "--ref-map", *a.ref_map,
                            "--merge-groups", "linear+alligator=cracks", "--groups", "cracks",
                            "--tol-m", str(a.val_tol), "--seg-m", str(a.val_seg),
                            "--min-recall", str(a.min_recall), "--min-precision", str(a.min_precision),
                            "--min-seg-f1", str(a.min_seg_f1), "--out-dir", p("validate")] \
                           + (["--boxes", p("clean")] if a.crackshape else [])
    if not use_masks:
        plan.pop("masks")
    steps = [s for s in _RUN_STEPS if s in plan]
    if a.only:
        missing = [s for s in a.only if s not in plan]
        if missing:
            sys.exit(f"--only {missing}: not in this run's plan {steps} (masks are not planned with --no-masks)")
        steps = [s for s in steps if s in a.only]
    if a.from_step:
        if a.from_step not in steps:
            sys.exit(f"--from-step must be one of {steps}")
        steps = steps[steps.index(a.from_step):]
    log(f"run folder: {run}\nplanned steps: {steps}")
    # settings of this run, for later (what CFG was, what was typed, when)
    with open(p("config.json"), "w", encoding="utf-8") as fj:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": list(sys.argv[1:]),
                   "args": {k: v for k, v in vars(a).items() if k != "func"}, "CFG": CFG}, fj, indent=2, default=str)
    t0 = time.time()
    for s in steps:
        mark = p(f"step_{s}.done")
        # --from-step X means: run X and everything after it, even if they were done before
        forced = a.redo or (a.from_step is not None and s in steps[steps.index(a.from_step):])
        if os.path.exists(mark) and not forced:
            log(f"\n=== {s}: already done, skipped (--redo to run again)")
            continue
        if forced and os.path.exists(mark):
            # this step is run AGAIN, so the results of every LATER step are out of date: forget their marks
            # (a first run does not touch them: labels / masks made by hand or earlier stay valid)
            for later in _RUN_STEPS[_RUN_STEPS.index(s) + 1:]:
                old_mark = p(f"step_{later}.done")
                if os.path.exists(old_mark):
                    os.remove(old_mark)
                    log(f"  [note] {s} runs again: the old result of {later} is out of date, its step mark was removed")
        if os.path.exists(mark):
            os.remove(mark)
        argv = [x for x in plan[s]]
        if s == "clean" and os.path.exists(p("locate_potholes", "locate_potholes.csv")):
            argv += ["--potholes-locate", p("locate_potholes", "locate_potholes.csv")]   # the dip test results
        log(f"\n=== {s}: damage_pipeline.py " + " ".join(f'"{x}"' if " " in x else x for x in argv))
        try:
            rc = main(argv)
        except SystemExit as e:             # the commands stop with sys.exit("message"): keep the message, add the hint
            rc = 0 if e.code is None else e.code
            if rc not in (0, None):
                sys.exit(f"{rc}\n[FAILED] step {s} stopped. Fix it and run the same command again: finished steps are skipped.")
        if rc not in (0, None):
            sys.exit(f"[FAILED] step {s} stopped with code {rc}. Fix it and run the same command again: finished steps are skipped.")
        with open(mark, "w") as f:
            f.write("done\n")
    log(f"\nFINISHED in {(time.time() - t0) / 60:.1f} min. Results:")
    log(f"  detections   {p('combined.csv')}   (rejected log: {p('rejected.csv')})")
    log(f"  positions    {p('locate_all', 'locate_all.csv')}")
    log(f"  potholes     {p('locate_potholes')}")
    log(f"  damages      {p('clean', 'damages_clean.csv')}   (summary: {p('clean', 'clean_summary.txt')})")
    if a.full:
        log(f"  map          {p('damage_map')}   (single picture of the whole street)")
    if a.reference:
        log(f"  validation   {p('validate', 'validate_summary.txt')}   (maps: validate_map_status.png)")
    if a.crackshape:
        log(f"  outlines     {p('crackshape', 'crack_shapes.geojson')}   (use it with `validate --damages ... --boxes {p('clean')}`)")
    return 0


def register_run_all(sub):
    p = sub.add_parser("run-all", help="the whole chain for one section, with restart",
                       description="cut -> detect -> masks -> merge -> locate -> clean. Example (one line): "
                                   "python damage_pipeline.py run-all --pano-dir \"D:\\...\\LB6, Camera 0deg\" "
                                   "--traj \"D:\\...\\Record.csv\" --weights D:\\...\\best.pt --run-dir D:\\...\\runs\\region1_s1 "
                                   "--cloud-dir D:\\...\\ground_tiles --package-root C:\\...\\previous_tests_vittorio "
                                   "--config C:\\...\\default.yaml --gallery")
    p.add_argument("--pano-dir", required=True)
    p.add_argument("--traj", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cloud", nargs="+", default=[], help="ground cloud file(s) (.las/.laz)")
    p.add_argument("--cloud-dir", nargs="+", default=[], help="folder(s) with ground tiles")
    p.add_argument("--package-root", default=None, help="previous_tests_vittorio (road masks)")
    p.add_argument("--config", default=None, help="its config/default.yaml (road masks)")
    p.add_argument("--road-mask", default=None, help="optional LiDAR road mask npz for the summaries / map")
    p.add_argument("--vehicle-mask", default=None, help="png of the camera / van (white = van): forced to not-road in every mask")
    p.add_argument("--cobble-ring", type=float, default=None, help="road mask setting passed to `masks` (CFG default if not given)")
    p.add_argument("--ground-class", type=int, default=None,
                   help="LiDAR class of the ground (CFG 2). Use -1 when the cloud file is already ground only")
    p.add_argument("--no-masks", action="store_true", help="skip the road masks (not recommended)")
    p.add_argument("--skip-masks-ok", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--preview", type=int, default=5, help="road mask previews for the first N panoramas")
    p.add_argument("--gallery", action="store_true")
    p.add_argument("--draw", action="store_true")
    p.add_argument("--no-tint", action="store_true", help="with --draw: panoramas without the green / red road colours")
    p.add_argument("--merge-mode", choices=["chain", "greedy"], default=None,
                   help="clean step 6: chain (CFG default) or greedy (no chaining of overlapping boxes, recommended)")
    p.add_argument("--crackshape", action="store_true", help="add the step crackshape (real crack outlines) after clean")
    p.add_argument("--full", action="store_true",
                   help="everything for a new section: greedy merge + crackshape + damage-map (schematic-light picture of the street) "
                        "+ validate when --reference is given")
    p.add_argument("--pano-size", nargs=2, type=int, default=None, metavar=("W", "H"),
                   help="panoramas of another size for this run only (default: the camera size in CFG). Smaller panoramas detect far fewer cracks")
    p.add_argument("--no-outlines", action="store_true",
                   help="--full without the crackshape step (outlines need the pixel detail of full-size panoramas); validate then uses the boxes")
    p.add_argument("--title", default=None, help="--full: name of the section in the title of the map (default: the run folder name)")
    p.add_argument("--map-halfwidth", type=float, default=None,
                   help="--full map: half width (m) of the road kept around the van path (default 5)")
    p.add_argument("--map-all-ground", action="store_true",
                   help="--full map: draw all the ground of the cloud (side streets, pavements, parking) instead of only the carriageway")
    p.add_argument("--reference", default=None, help="expert layer (.shp / .geojson): adds the step validate")
    p.add_argument("--ref-class-field", default="Damage Typ", help="validate step: attribute of the reference with the damage type")
    p.add_argument("--ref-map", nargs="*", default=["Crack=linear"], help='validate step: value=class pairs')
    p.add_argument("--val-tol", type=float, default=0.5, help="validate step: tolerance, m (protocol 0.5)")
    p.add_argument("--val-seg", type=float, default=2.0, help="validate step: road segment, m (protocol 2)")
    p.add_argument("--min-recall", type=float, default=0.60, help="validate step: criterion object recall")
    p.add_argument("--min-precision", type=float, default=0.40, help="validate step: criterion object precision")
    p.add_argument("--min-seg-f1", type=float, default=0.70, help="validate step: criterion segment F1")
    p.add_argument("--only", nargs="+", choices=_RUN_STEPS, default=None)
    p.add_argument("--from-step", choices=_RUN_STEPS, default=None)
    p.add_argument("--redo", action="store_true", help="run the steps again even if they are marked done")
    p.set_defaults(func=cmd_run_all)


# =====================================================================================================
# main
# =====================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(prog="damage_pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")
    for name in sorted(k for k in globals() if k.startswith("register_")):
        globals()[name](sub)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
