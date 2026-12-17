"""Road masks of equirectangular panoramas with Mask2Former (Swin-L) trained on Mapillary Vistas.

Each panorama is cut into 8 perspective views (every 45 deg, looking 30 deg down, 90 deg field of view), every
view is segmented into the 65 Vistas classes, and the class probabilities of all views that see a panorama pixel
are blended, weighted by how close the pixel is to each view centre (no seams where two views disagree). The label map is kept (<stem>_labels.png) and turned into a road mask in the format of
damage_pipeline.py (<stem>_road.png: 255 road, 0 not road, 128 unseen = above the views / the survey vehicle).

Road = Road, lane markings, crosswalk, manhole, pothole, catch basin, bike lane (painted bike / bus lanes on the
asphalt). Parking bays are not road (--with-parking adds Parking, Service Lane), and, as in damage_pipeline.py, to the side of the van the ground beyond a
parked car is not road (its _msk_beyond_parked_cars rule is called), and neither is the ground beyond the curb
(parking bays, sidewalk); --no-beyond-cars switches both off. Model: facebook/mask2former-swin-large-mapillary-vistas-semantic (downloaded by transformers).

Road = arg-max label (--prob-thr t: blended probability of the road classes >= t, <stem>_roadprob.png is kept), then
two clean-ups (images only, no LiDAR):
  * keep_connected: only road connected to the road next to the van (no islands on a far carriageway or a plaza);
  * beyond_curb_line: the curb rule carried across the gaps of the curb. The road-side edge of the curb is followed
    along the road on each side in ground coordinates (camera heights, so no camera height is needed); where the
    curb steps outwards for a short stretch (side-street mouth, plaza, entrance, bay) the line is bridged by a grey
    opening of 4 camera heights (~10 m), and road beyond the line + 0.25 h (~0.6 m) is not road.
--no-connected / --no-curb-line switch them off. --save-manholes writes <stem>_manholes.png (Vistas Manhole and
Catch Basin) so that pothole detections on a manhole can be rejected. Masks can be rebuilt from saved label maps
without the model with --labels-dir.

    python scripts/road_mask_vistas.py --pano-dir <panoramas> --out-dir outputs/road_masks_best/section2 \
        --vehicle-mask vehicle_mask.png --save-manholes
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import cv2
import numpy as np

MODEL = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
ROAD = ("Road", "Lane Marking - General", "Lane Marking - Crosswalk", "Crosswalk - Plain", "Manhole",
        "Pothole", "Catch Basin", "Bike Lane")     # Bike Lane: painted bike / bus lanes on the carriageway
ROAD_WIDE = ROAD + ("Parking", "Service Lane")
VEHICLE = ("Ego Vehicle", "Car Mount")
PARKED = ("Car", "Truck", "Bus", "Caravan", "Trailer", "Other Vehicle")   # cars for the parked-car rule
KEEP_BELOW_DEG = 50.0              # damage_pipeline.py masks keep_below: the parked-car rule looks this far down
_DP = None


UNSEEN, ROAD_V, NOT_ROAD = 128, 255, 0


def _damage_pipeline():
    """damage_pipeline.py of the user (third_party/), for its own mask rules."""
    global _DP
    if _DP is None:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "damage_pipeline.py")
        spec = importlib.util.spec_from_file_location("damage_pipeline", path)
        _DP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_DP)
    return _DP


def view_axes(yaw_deg, pitch_deg):
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    f = np.array([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)])
    r = np.array([np.cos(y), 0.0, -np.sin(y)])
    return f, r, np.cross(f, r)


def render_view(pano, f, r, u, size, fov):
    H, W = pano.shape[:2]
    fl = size / 2 / np.tan(np.radians(fov) / 2)
    py, px = np.mgrid[0:size, 0:size].astype(np.float64)
    d = f + ((px + 0.5 - size / 2) / fl)[..., None] * r - ((py + 0.5 - size / 2) / fl)[..., None] * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1, 1))
    mx = ((lon / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
    my = ((0.5 - lat / np.pi) * H - 0.5).astype(np.float32)
    return cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def view_probabilities(out):
    """per-pixel class probabilities of Mask2Former outputs: (B, classes, h, w) at 1/4 of the input size."""
    import torch
    cls = out.class_queries_logits.float().softmax(-1)[..., :-1]
    masks = out.masks_queries_logits.float().sigmoid()
    seg = torch.einsum("bqc,bqhw->bchw", cls, masks)
    return seg / seg.sum(1, keepdim=True).clamp_min(1e-6)


def back_project_soft(probs, views, shape, fov, min_lat=-85.0, max_lat=None, power=4.0, chunk_rows=128,
                      prob_ids=None):
    """panorama label map from the view probabilities (torch, V x C x h x w): each pixel blends every view
    that sees it, weight = cos(angle to the view centre) ** power; 255 = not covered.
    prob_ids: class ids whose summed blended probability is also returned (uint8, 0..255)."""
    import torch
    import torch.nn.functional as F
    Hm, Wm = shape
    t = np.tan(np.radians(fov) / 2)
    dev = probs.device
    out = np.full(shape, 255, np.uint8)
    pout = np.zeros(shape, np.uint8) if prob_ids is not None else None
    lat_rows = (0.5 - (np.arange(Hm) + 0.5) / Hm) * 180.0
    rows = np.flatnonzero((lat_rows >= min_lat) & ((lat_rows <= max_lat) if max_lat is not None else True))
    lon = torch.tensor(((np.arange(Wm) + 0.5) / Wm - 0.5) * 2 * np.pi, device=dev, dtype=torch.float32)
    for r0 in range(0, len(rows), chunk_rows):
        rr = rows[r0:r0 + chunk_rows]
        lat = torch.tensor(np.radians(lat_rows[rr]), device=dev, dtype=torch.float32)[:, None]
        d = torch.stack([torch.cos(lat) * torch.sin(lon), torch.sin(lat).expand(-1, Wm),
                         torch.cos(lat) * torch.cos(lon)], -1).reshape(-1, 3)
        acc = torch.zeros(probs.shape[1], d.shape[0], device=dev)
        wsum = torch.zeros(d.shape[0], device=dev)
        for k, (f, r, u) in enumerate(views):
            f_, r_, u_ = (torch.tensor(v, device=dev, dtype=torch.float32) for v in (f, r, u))
            z = d @ f_
            x = (d @ r_) / z.clamp_min(1e-6) / t
            y = -(d @ u_) / z.clamp_min(1e-6) / t
            ok = (z > 0) & (x.abs() <= 1) & (y.abs() <= 1)
            if not ok.any():
                continue
            grid = torch.stack([x[ok], y[ok]], -1)[None, None]
            smp = F.grid_sample(probs[k:k + 1], grid, mode="bilinear", align_corners=False)[0, :, 0]
            w = z[ok] ** power
            acc[:, ok] += smp * w
            wsum[ok] += w
        lab = acc.argmax(0).to(torch.uint8).cpu().numpy()
        lab[(wsum == 0).cpu().numpy()] = 255
        out[rr] = lab.reshape(len(rr), Wm)
        if pout is not None:
            pr = acc[list(prob_ids)].sum(0) / wsum.clamp_min(1e-6)
            pout[rr] = (pr.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy().reshape(len(rr), Wm)
    return out if pout is None else (out, pout)


def _curb_runs(col, gap=2):
    """(bottom, top) row of each run of curb pixels in one column, from the van (bottom) up; gaps <= gap merged."""
    r = np.flatnonzero(col)
    if len(r) == 0:
        return []
    cut = np.flatnonzero(np.diff(r) > gap + 1)
    starts = np.r_[0, cut + 1]
    ends = np.r_[cut, len(r) - 1]
    return [(r[e], r[b]) for b, e in zip(starts, ends)][::-1]


def is_separator(road_col, top, beyond_px=12, frac=0.6):
    """a curb with carriageway (road classes) right beyond it may be a lane separator (bus / bike lane kerb)."""
    seg = road_col[max(top - beyond_px, 0):top]
    return len(seg) > 0 and seg.mean() > frac


def edge_run(runs, road_col, dist_col=None, max_lane=None):
    """index of the curb run that bounds the carriageway in one column (runs from the van outwards, see _curb_runs):
    the first one, unless road_col is given and it is a lane separator (road right beyond it; with max_lane, also
    another curb farther out, at most max_lane camera heights beyond, with mostly road in between); then the next."""
    i = 0
    while i < len(runs):
        bot, top = runs[i]
        if road_col is None or not is_separator(road_col, top):
            return i
        if max_lane is not None:
            if i + 1 >= len(runs):
                return i
            nb, nt = runs[i + 1]
            between = road_col[nb + 1:top]
            if not (np.isfinite(dist_col[nb]) and dist_col[nb] - dist_col[bot] <= max_lane
                    and (len(between) == 0 or between.mean() > 0.6)):
                return i
        i += 1
    return None


def beyond_curb(mask, curb, side_min=40.0, side_max=140.0, keep_below=KEEP_BELOW_DEG, curb_from=-75.0,
                min_curb_px=3, road_lab=None):
    """same idea as _msk_beyond_parked_cars of damage_pipeline.py: to the SIDE of the van, going away from the van
    (up a column), once the curb is crossed the ground is the parking bay / sidewalk side: not road.
    The curb is looked for from curb_from deg (just above the van) up to the horizon: the van often drives right
    next to it; road is only removed in the keep_below band. road_lab (road classes of the label map): curbs with
    road right beyond them are lane separators and are passed over (the next curb out is used)."""
    MH, MW = mask.shape
    lon = ((np.arange(MW) + 0.5) / MW - 0.5) * 360.0
    lat = 90.0 - (np.arange(MH) + 0.5) / MH * 180.0
    search = (lat < 0) & (lat >= curb_from)
    ground = (lat < 0) & (lat >= -keep_below)
    out = mask.copy()
    dist = _GXY_dist(mask.shape)
    for c in np.flatnonzero((np.abs(lon) >= side_min) & (np.abs(lon) <= side_max)):
        col = curb[:, c] & search
        if col.sum() < min_curb_px:
            continue
        runs = [r for r in _curb_runs(col) if r[0] - r[1] + 1 >= min_curb_px]
        k = edge_run(runs, None if road_lab is None else road_lab[:, c], dist) if runs else None
        if k is None:
            continue
        top = runs[k][1]                                         # far edge of the curb bounding the carriageway
        out[ground & (np.arange(MH) < top) & (out[:, c] == ROAD_V), c] = NOT_ROAD
    return out


def _ground_xy(shape):
    """for every panorama pixel below the horizon: ground position in camera heights (x forward, y right);
    nan above -1 deg. Only directions are used, so no camera height is needed."""
    Hm, Wm = shape
    lon = np.radians(((np.arange(Wm) + 0.5) / Wm - 0.5) * 360.0)[None, :]
    lat = (90.0 - (np.arange(Hm) + 0.5) / Hm * 180.0)[:, None]
    rho = np.where(lat < -1.0, 1.0 / np.tan(np.radians(np.maximum(-lat, 1e-3))), np.nan)
    return rho * np.cos(lon), rho * np.sin(lon), rho


_GXY = {}


def _gxy(shape):
    """cached _ground_xy."""
    if shape not in _GXY:
        _GXY[shape] = _ground_xy(shape)
    return _GXY[shape]


def _GXY_dist(shape):
    """horizontal ground distance from the camera (camera heights) of each panorama row (nan above -1 deg)."""
    return _gxy(shape)[2][:, 0]


def keep_connected(mask, seed_lat=-55.0):
    """keep only the road connected to the road right next to the van (below seed_lat): isolated patches
    (crosswalks across a far carriageway, bits of plaza or courtyard) are not the surveyed road."""
    Hm, Wm = mask.shape
    r = (mask == ROAD_V).astype(np.uint8)
    rr = np.concatenate([r, r], 1)                               # the panorama wraps around
    _, cc = cv2.connectedComponents(rr, connectivity=8)
    lat = 90.0 - (np.arange(Hm) + 0.5) / Hm * 180.0
    seeds = cc[lat < seed_lat]
    keep = np.unique(seeds[seeds > 0])
    k = np.isin(cc, keep)
    k = k[:, :Wm] | k[:, Wm:]
    out = mask.copy()
    out[(mask == ROAD_V) & ~k] = NOT_ROAD
    return out


def curb_points(mask, curb, road, lat_from=-80.0, lat_to=-8.0, near_px=6, road_lab=None):
    """ground points (x, y in camera heights) of the road-side edge of the curb: in every column the curb pixel
    nearest to the van that has road just below it (between the van and the curb); lane separators (road_lab
    beyond the curb, see is_separator) are passed over."""
    Hm, Wm = mask.shape
    GX, GY, _ = _gxy(mask.shape)
    lat = 90.0 - (np.arange(Hm) + 0.5) / Hm * 180.0
    band = (lat < lat_to) & (lat > lat_from)
    c = curb & band[:, None]
    dist = _GXY_dist(mask.shape)
    pts = []
    for col in np.flatnonzero(c.any(0)):
        runs = _curb_runs(c[:, col])
        k = edge_run(runs, None if road_lab is None else road_lab[:, col], dist)
        if k is None:
            continue
        bot = runs[k][0]
        if road[bot + 1:bot + 1 + near_px, col].any():
            pts.append((GX[bot, col], GY[bot, col]))
    return np.array(pts, float).reshape(-1, 2)


def _curb_edge(q, binw=0.25, xr=8.0, open_w=4.0, min_pts=3, pct=10):
    """lateral position of the curb along the road for one side (q: x, lateral > 0): per 0.25 h bin the near
    curb, gaps interpolated, then a grey opening of open_w camera heights removes outward bumps narrower than
    that (side-street mouths, plazas, a bay behind the curb line) but keeps curves and lasting widenings."""
    from scipy.ndimage import grey_opening
    xb = np.arange(-xr, xr + 1e-9, binw)
    idx = np.round((q[:, 0] + xr) / binw).astype(int)
    v = np.full(len(xb), np.nan)
    for b in np.unique(idx):
        if 0 <= b < len(xb):
            yy = q[idx == b, 1]
            if len(yy) >= min_pts:
                v[b] = np.percentile(yy, pct)
    ok = np.flatnonzero(np.isfinite(v))
    if len(ok) < 4:
        return None
    i0, i1 = ok[0], ok[-1]
    seg = np.interp(np.arange(i0, i1 + 1), ok, v[ok])
    k = max(int(round(open_w / binw)), 1)
    pad = np.concatenate([np.full(k, seg[0]), seg, np.full(k, seg[-1])])
    seg = grey_opening(pad, size=k)[k:-k]
    return xb[i0:i1 + 1], seg


def beyond_curb_line(mask, curb, road, margin=0.25, ext=0.75, max_rho=8.0, open_w=4.0, min_side=0.3,
                     road_lab=None):
    """the curb rule carried across the gaps of the curb: on each side of the van the line of the curb is
    followed along the road (in ground coordinates, camera heights), side-street mouths, plazas, entrances and
    bays where the curb steps outwards are bridged, and road farther out than that line + margin (camera
    heights, 0.25 h ~ 0.6 m) is not road. Only within the stretch where the curb is seen (+ ext)."""
    GX, GY, rho = _gxy(mask.shape)
    p = curb_points(mask, curb, road, road_lab=road_lab)
    out = mask.copy()
    sel = np.isfinite(rho) & (rho < max_rho) & (out == ROAD_V)
    for sgn in (1, -1):
        q = p[p[:, 1] * sgn > min_side] * np.array([1, sgn])
        if len(q) < 20:
            continue
        r = _curb_edge(q, open_w=open_w)
        if r is None:
            continue
        xb, e = r
        ef = np.interp(GX, xb, e)
        out[sel & (GX > xb[0] - ext) & (GX < xb[-1] + ext) & (GY * sgn > ef + margin)] = NOT_ROAD
    return out


def road_mask(lab, id2label, strict=True, vehicle=None, beyond_cars=True, curb_line=True, connected=True,
              road_prob=None, prob_thr=None, separators=False):
    """road mask from a label map. beyond_cars: the parked-car rule of damage_pipeline.py
    (_msk_beyond_parked_cars): to the side of the van, the ground beyond a parked car is not road; and the curb
    rule (beyond_curb). curb_line: the curb rule across the gaps of the curb (beyond_curb_line).
    connected: only the road connected to the road next to the van. road_prob / prob_thr: road where the blended
    probability of the road classes is >= prob_thr (instead of the arg-max label). separators: a curb with road
    classes right beyond it is taken for a lane separator (kerb of a bus / bike lane) and the next curb out is used
    for the curb rules (off by default: it also keeps road-looking ground beyond real curbs)."""
    names = ROAD if strict else ROAD_WIDE
    road_ids = [i for i, n in id2label.items() if n in names]
    veh_ids = [i for i, n in id2label.items() if n in VEHICLE]
    is_road = np.isin(lab, road_ids)
    if road_prob is not None and prob_thr is not None:
        is_road = road_prob >= prob_thr * 255
    m = np.where(is_road, ROAD_V, NOT_ROAD).astype(np.uint8)
    curb = np.isin(lab, [i for i, n in id2label.items() if n == "Curb"])
    if beyond_cars:
        car = np.isin(lab, [i for i, n in id2label.items() if n in PARKED])
        m, _ = _damage_pipeline()._msk_beyond_parked_cars(m, car, keep_below=KEEP_BELOW_DEG)
        m = beyond_curb(m, curb, road_lab=is_road if separators else None)
    m[(lab == 255) | np.isin(lab, veh_ids)] = UNSEEN
    if vehicle is not None:
        m[vehicle] = UNSEEN
    if connected:
        m = keep_connected(m)
    if curb_line:
        m = beyond_curb_line(m, curb, m == ROAD_V, road_lab=is_road if separators else None)
    return m


def view_set(spec):
    """'yaw_step:pitch:fov[,yaw_step:pitch:fov...]' -> list of (yaw, pitch, fov)."""
    out = []
    for part in spec.split(","):
        st, pi, fv = (float(x) for x in part.split(":"))
        out += [(y, pi, fv) for y in np.arange(0, 360, st)]
    return out


def segment_pano(pano, model, proc, views, view_size, device, flip=False, shape=(1536, 3072), prob_ids=None,
                 batch=4):
    """label map (and blended probability of prob_ids) of one panorama. views: (yaw, pitch, fov); views with
    the same fov are back-projected together, different fovs are blended by the same cos-weight."""
    import torch
    axes = [view_axes(y, p) for y, p, _ in views]
    probs = []
    for i in range(0, len(views), batch):
        imgs = [cv2.cvtColor(render_view(pano, *axes[k], view_size, views[k][2]), cv2.COLOR_BGR2RGB)
                for k in range(i, min(i + batch, len(views)))]
        bt = proc(images=imgs, return_tensors="pt", size={"shortest_edge": view_size, "longest_edge": view_size})
        pv = bt["pixel_values"].to(device)
        pv = pv.half() if device == "cuda" else pv
        with torch.no_grad():
            pr = view_probabilities(model(pixel_values=pv))
            if flip:
                pf = view_probabilities(model(pixel_values=torch.flip(pv, [-1])))
                pr = 0.5 * (pr + torch.flip(pf, [-1]))
        probs.append(pr)
    probs = torch.cat(probs)
    fovs = sorted({v[2] for v in views})
    if len(fovs) != 1:
        raise ValueError("one field of view per run")
    max_lat = max(p + f / 2 for _, p, f in views) - 1
    return back_project_soft(probs, axes, shape, fovs[0], max_lat=max_lat, prob_ids=prob_ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pano-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vehicle-mask", help="png, non-zero = survey vehicle (set to unseen)")
    ap.add_argument("--mask-size", default="3072x1536", help="size of the output masks (WxH)")
    ap.add_argument("--view-size", type=int, default=1024)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--pitch", type=float, default=-30.0)
    ap.add_argument("--views", help="view set 'yaw_step:pitch:fov[,...]' (default 45:<pitch>:<fov>)")
    ap.add_argument("--pano-scale", type=float, default=0.5, help="panorama resize before cutting the views")
    ap.add_argument("--flip", action="store_true", help="test-time augmentation: also segment the mirrored views")
    ap.add_argument("--save-prob", action="store_true", help="(default, kept for old commands) write "
                    "<stem>_roadprob.png: blended probability of the road classes, 0..255")
    ap.add_argument("--prob-thr", type=float, default=0.0, help="road where the summed probability of the road "
                    "classes >= this (needs _roadprob.png); 0 (default) = arg-max label")
    ap.add_argument("--with-parking", action="store_true", help="road also Parking / Bike Lane / Service Lane")
    ap.add_argument("--no-beyond-cars", action="store_true",
                    help="keep the ground beyond parked cars (switch off the parked-car rule of damage_pipeline.py)")
    ap.add_argument("--no-curb-line", action="store_true", help="do not carry the curb rule across curb gaps")
    ap.add_argument("--lane-separators", action="store_true", help="curbs with road right beyond them are lane "
                    "separators (kerb-separated bus / bike lanes stay road); more road beyond real curbs too")
    ap.add_argument("--no-connected", action="store_true", help="keep road patches not connected to the van")
    ap.add_argument("--save-manholes", action="store_true", help="also write <stem>_manholes.png: 255 where Vistas "
                    "sees a manhole / catch basin (road furniture, not potholes: to reject such pothole detections)")
    ap.add_argument("--labels-dir", help="read <stem>_labels.png (and _roadprob.png) from here: no model run")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from transformers import AutoConfig
    id2label = {int(k): v for k, v in AutoConfig.from_pretrained(MODEL).id2label.items()}
    names = ROAD if not a.with_parking else ROAD_WIDE
    road_ids = [i for i, n in id2label.items() if n in names]
    model = proc = None

    os.makedirs(a.out_dir, exist_ok=True)
    Wm, Hm = map(int, a.mask_size.lower().split("x"))
    veh = None
    if a.vehicle_mask:
        v = cv2.imdecode(np.fromfile(a.vehicle_mask, np.uint8), cv2.IMREAD_GRAYSCALE)
        veh = cv2.resize(v, (Wm, Hm), interpolation=cv2.INTER_NEAREST) > 0
    views = view_set(a.views or f"45:{a.pitch}:{a.fov}")
    panos = sorted(glob.glob(os.path.join(a.pano_dir, "*.jpg")))[::a.every]
    t0 = time.time()
    for n, p in enumerate(panos):
        stem = os.path.splitext(os.path.basename(p))[0]
        src = a.labels_dir or a.out_dir
        out_lab = os.path.join(src, f"{stem}_labels.png")
        out_prob = os.path.join(src, f"{stem}_roadprob.png")
        prob = None
        if os.path.exists(out_lab) and (os.path.exists(out_prob) or a.labels_dir or a.prob_thr <= 0):
            lab = cv2.imread(out_lab, cv2.IMREAD_GRAYSCALE)
            if os.path.exists(out_prob):
                prob = cv2.imread(out_prob, cv2.IMREAD_GRAYSCALE)
        elif a.labels_dir:
            continue
        else:
            if model is None:
                import torch  # noqa: F401
                from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
                proc = AutoImageProcessor.from_pretrained(MODEL)
                model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).to(a.device).eval()
                if a.device == "cuda":
                    model = model.half()
            pano = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            if a.pano_scale != 1:
                pano = cv2.resize(pano, (int(pano.shape[1] * a.pano_scale), int(pano.shape[0] * a.pano_scale)),
                                  interpolation=cv2.INTER_AREA)
            lab, prob = segment_pano(pano, model, proc, views, a.view_size, a.device, a.flip, (Hm, Wm), road_ids)
            cv2.imwrite(out_lab, lab)
            if prob is not None:
                cv2.imwrite(out_prob, prob)
        m = road_mask(lab, id2label, not a.with_parking, veh, not a.no_beyond_cars, not a.no_curb_line,
                      not a.no_connected, prob, a.prob_thr if a.prob_thr > 0 else None, a.lane_separators)
        cv2.imwrite(os.path.join(a.out_dir, f"{stem}_road.png"), m)
        if a.save_manholes:
            mh = np.isin(lab, [i for i, n in id2label.items() if n in ("Manhole", "Catch Basin")])
            cv2.imwrite(os.path.join(a.out_dir, f"{stem}_manholes.png"), np.where(mh, 255, 0).astype(np.uint8))
        print(f"{n + 1}/{len(panos)} {stem}  {time.time() - t0:.0f}s", flush=True)


def masks_from_labels(label_dir, out_dir, strict=True, vehicle_mask=None, beyond_cars=True, curb_line=True,
                      connected=True):
    """rebuild <stem>_road.png from saved <stem>_labels.png (another class set, no model run)."""
    from transformers import AutoConfig
    id2label = {int(k): v for k, v in AutoConfig.from_pretrained(MODEL).id2label.items()}
    os.makedirs(out_dir, exist_ok=True)
    veh = None
    for p in sorted(glob.glob(os.path.join(label_dir, "*_labels.png"))):
        lab = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if vehicle_mask and veh is None:
            v = cv2.imdecode(np.fromfile(vehicle_mask, np.uint8), cv2.IMREAD_GRAYSCALE)
            veh = cv2.resize(v, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        stem = os.path.basename(p)[:-len("_labels.png")]
        cv2.imwrite(os.path.join(out_dir, f"{stem}_road.png"),
                    road_mask(lab, id2label, strict, veh, beyond_cars, curb_line, connected))


if __name__ == "__main__":
    main()
