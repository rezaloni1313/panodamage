"""Road masks of equirectangular panoramas with Mask2Former (Swin-L) trained on Mapillary Vistas.

Each panorama is cut into 8 perspective views (every 45 deg, looking 30 deg down, 90 deg field of view), every
view is segmented into the 65 Vistas classes, and the class probabilities of all views that see a panorama pixel
are blended, weighted by how close the pixel is to each view centre (no seams where two views disagree). The label map is kept (<stem>_labels.png) and turned into a road mask in the format of
damage_pipeline.py (<stem>_road.png: 255 road, 0 not road, 128 unseen = above the views / the survey vehicle).

Road = Road, lane markings, crosswalk, manhole, pothole, catch basin. Parking bays are not road (--with-parking
adds Parking, Bike Lane, Service Lane), and, as in damage_pipeline.py, to the side of the van the ground beyond a
parked car is not road (its _msk_beyond_parked_cars rule is called), and neither is the ground beyond the curb
(parking bays, sidewalk); --no-beyond-cars switches both off. Model: facebook/mask2former-swin-large-mapillary-vistas-semantic (downloaded by transformers).

    python scripts/road_mask_vistas.py --pano-dir <panoramas> --out-dir outputs/road_masks_vistas \
        --vehicle-mask vehicle_mask.png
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
        "Pothole", "Catch Basin")
ROAD_WIDE = ROAD + ("Parking", "Bike Lane", "Service Lane")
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


def back_project_soft(probs, views, shape, fov, min_lat=-85.0, max_lat=None, power=4.0, chunk_rows=128):
    """panorama label map from the view probabilities (torch, V x C x h x w): each pixel blends every view
    that sees it, weight = cos(angle to the view centre) ** power; 255 = not covered."""
    import torch
    import torch.nn.functional as F
    Hm, Wm = shape
    t = np.tan(np.radians(fov) / 2)
    dev = probs.device
    out = np.full(shape, 255, np.uint8)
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
    return out


def beyond_curb(mask, curb, side_min=40.0, side_max=140.0, keep_below=KEEP_BELOW_DEG, curb_from=-75.0,
                min_curb_px=3):
    """same idea as _msk_beyond_parked_cars of damage_pipeline.py: to the SIDE of the van, going away from the van
    (up a column), once the curb is crossed the ground is the parking bay / sidewalk side: not road.
    The curb is looked for from curb_from deg (just above the van) up to the horizon: the van often drives right
    next to it; road is only removed in the keep_below band."""
    MH, MW = mask.shape
    lon = ((np.arange(MW) + 0.5) / MW - 0.5) * 360.0
    lat = 90.0 - (np.arange(MH) + 0.5) / MH * 180.0
    search = (lat < 0) & (lat >= curb_from)
    ground = (lat < 0) & (lat >= -keep_below)
    out = mask.copy()
    for c in np.flatnonzero((np.abs(lon) >= side_min) & (np.abs(lon) <= side_max)):
        rows = np.flatnonzero(curb[:, c] & search)
        if len(rows) < min_curb_px:
            continue
        near = rows.max()                                        # curb closest to the van in this column
        top = rows[rows >= near - 40].min()                      # far edge of that curb
        out[ground & (np.arange(MH) < top) & (out[:, c] == ROAD_V), c] = NOT_ROAD
    return out


def road_mask(lab, id2label, strict=True, vehicle=None, beyond_cars=True):
    """road mask from a label map. beyond_cars: the parked-car rule of damage_pipeline.py
    (_msk_beyond_parked_cars): to the side of the van, the ground beyond a parked car is not road."""
    names = ROAD if strict else ROAD_WIDE
    road_ids = [i for i, n in id2label.items() if n in names]
    veh_ids = [i for i, n in id2label.items() if n in VEHICLE]
    m = np.where(np.isin(lab, road_ids), ROAD_V, NOT_ROAD).astype(np.uint8)
    if beyond_cars:
        car = np.isin(lab, [i for i, n in id2label.items() if n in PARKED])
        m, _ = _damage_pipeline()._msk_beyond_parked_cars(m, car, keep_below=KEEP_BELOW_DEG)
        m = beyond_curb(m, np.isin(lab, [i for i, n in id2label.items() if n == "Curb"]))
    m[(lab == 255) | np.isin(lab, veh_ids)] = UNSEEN
    if vehicle is not None:
        m[vehicle] = UNSEEN
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pano-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vehicle-mask", help="png, non-zero = survey vehicle (set to unseen)")
    ap.add_argument("--mask-size", default="3072x1536", help="size of the output masks (WxH)")
    ap.add_argument("--view-size", type=int, default=1024)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--pitch", type=float, default=-30.0)
    ap.add_argument("--with-parking", action="store_true", help="road also Parking / Bike Lane / Service Lane")
    ap.add_argument("--no-beyond-cars", action="store_true",
                    help="keep the ground beyond parked cars (switch off the parked-car rule of damage_pipeline.py)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).to(a.device).eval()
    if a.device == "cuda":
        model = model.half()
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    os.makedirs(a.out_dir, exist_ok=True)
    Wm, Hm = map(int, a.mask_size.lower().split("x"))
    veh = None
    if a.vehicle_mask:
        v = cv2.imdecode(np.fromfile(a.vehicle_mask, np.uint8), cv2.IMREAD_GRAYSCALE)
        veh = cv2.resize(v, (Wm, Hm), interpolation=cv2.INTER_NEAREST) > 0
    views = [view_axes(y, a.pitch) for y in range(0, 360, 45)]
    panos = sorted(glob.glob(os.path.join(a.pano_dir, "*.jpg")))[::a.every]
    t0 = time.time()
    for n, p in enumerate(panos):
        stem = os.path.splitext(os.path.basename(p))[0]
        out_lab = os.path.join(a.out_dir, f"{stem}_labels.png")
        if os.path.exists(out_lab):
            lab = cv2.imread(out_lab, cv2.IMREAD_GRAYSCALE)
        else:
            pano = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            pano = cv2.resize(pano, (pano.shape[1] // 2, pano.shape[0] // 2), interpolation=cv2.INTER_AREA)
            imgs = [cv2.cvtColor(render_view(pano, *v, a.view_size, a.fov), cv2.COLOR_BGR2RGB) for v in views]
            probs = []
            for i in range(0, len(imgs), 4):
                batch = proc(images=imgs[i:i + 4], return_tensors="pt",
                             size={"shortest_edge": a.view_size, "longest_edge": a.view_size})
                pv = batch["pixel_values"].to(a.device)
                with torch.no_grad():
                    o = model(pixel_values=pv.half() if a.device == "cuda" else pv)
                probs.append(view_probabilities(o))
            lab = back_project_soft(torch.cat(probs), views, (Hm, Wm), a.fov, max_lat=a.pitch + a.fov / 2 - 1)
            cv2.imwrite(out_lab, lab)
        cv2.imwrite(os.path.join(a.out_dir, f"{stem}_road.png"), road_mask(lab, id2label, not a.with_parking, veh,
                                                                              not a.no_beyond_cars))
        print(f"{n + 1}/{len(panos)} {stem}  {time.time() - t0:.0f}s", flush=True)


def masks_from_labels(label_dir, out_dir, strict=True, vehicle_mask=None, beyond_cars=True):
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
        cv2.imwrite(os.path.join(out_dir, f"{stem}_road.png"), road_mask(lab, id2label, strict, veh, beyond_cars))


if __name__ == "__main__":
    main()
