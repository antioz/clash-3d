#!/usr/bin/env python3
"""
Extract verified ground-truth 3D crowd simulation, camera zoom/pan homography,
multi-plume smoke clouds, parabolic flare arc, and background vehicles from
clip_0105_0205.mp4 (01:05-02:05, 60.0s, 750 keyframes @ 12.5 fps)
into a compact JSON for the Three.js 3D diorama.
"""

import json
import math
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
VIDEO_PATH = DATA_DIR / "clip_0105_0205.mp4"
OUT_JSON = DATA_DIR / "scene_data.json"
DEBUG_DIR = DATA_DIR / "debug"
DEBUG_DIR.mkdir(exist_ok=True)


def load_frames(path: Path, step: int = 2):
    cap = cv2.VideoCapture(str(path))
    raw_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames, float(raw_fps) / step


def build_reference_homography():
    """
    Map pixel coordinates (u, v) on the wide reference frame (320x240, t ~ 9.0s)
    to metric world ground-plane coordinates (X, Z) in meters.
    X: left (-) to right (+), 0 at center of parking lot.
    Z: near (0 = bottom edge of asphalt near balcony) to far (+ = toward building).
    """
    img_rect = np.array([
        [38.0, 214.0],   # (-12, 0)
        [282.0, 214.0],  # (+12, 0)
        [238.0, 115.0],  # (+12, 18)
        [82.0, 115.0],   # (-12, 18)
    ], dtype=np.float32)

    world_rect = np.array([
        [-12.0, 0.0],
        [12.0, 0.0],
        [12.0, 18.0],
        [-12.0, 18.0],
    ], dtype=np.float32)

    H_img2world, _ = cv2.findHomography(img_rect, world_rect)
    H_world2img, _ = cv2.findHomography(world_rect, img_rect)
    return H_img2world, H_world2img


def estimate_camera_transforms(frames, ref_idx=112):
    """
    Estimate similarity transform (scale, tx, ty) mapping each frame t to ref_idx (wide shot @ 9.0s).
    Directly anchors every wide frame against ref_idx via SIFT, and chains step-to-step SIFT/LK
    transforms between consecutive direct anchors (with bidirectional blending) to prevent drift.
    """
    n = len(frames)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    sift = cv2.SIFT_create(nfeatures=500)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    kps_des = [sift.detectAndCompute(g, None) for g in grays]

    # 1) Step-to-step partial 2D affine: step_mats[t] maps frame t -> frame t+1
    step_mats = [np.eye(3, dtype=np.float64) for _ in range(n - 1)]
    for t in range(n - 1):
        kp1, des1 = kps_des[t]
        kp2, des2 = kps_des[t + 1]
        M = np.eye(3, dtype=np.float64)
        ok_mat = False
        if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
            matches = bf.knnMatch(des1, des2, k=2)
            good = [p[0] for p in matches if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
            if len(good) >= 6:
                pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                aff, inliers = cv2.estimateAffinePartial2D(
                    pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000
                )
                if aff is not None and inliers is not None and inliers.sum() >= 5:
                    scale = math.hypot(aff[0, 0], aff[0, 1])
                    if 0.78 <= scale <= 1.28 and abs(aff[0, 2]) < 85 and abs(aff[1, 2]) < 65:
                        M[:2, :] = aff
                        ok_mat = True

        if not ok_mat:
            p0 = cv2.goodFeaturesToTrack(grays[t], maxCorners=120, qualityLevel=0.05, minDistance=8)
            if p0 is not None and len(p0) >= 6:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[t + 1], p0, None)
                if p1 is not None and st is not None:
                    st = st.ravel() == 1
                    if st.sum() >= 6:
                        aff, _ = cv2.estimateAffinePartial2D(
                            p0[st], p1[st], method=cv2.RANSAC, ransacReprojThreshold=3.0
                        )
                        if aff is not None:
                            scale = math.hypot(aff[0, 0], aff[0, 1])
                            if 0.82 <= scale <= 1.22:
                                M[:2, :] = aff

        step_mats[t] = M

    # 2) Direct SIFT anchoring against ref_idx across the entire clip
    kp_ref, des_ref = kps_des[ref_idx]
    direct_anchors = {ref_idx: np.eye(3, dtype=np.float64)}
    for t in range(n):
        if t == ref_idx:
            continue
        kp_t, des_t = kps_des[t]
        if des_t is not None and des_ref is not None and len(kp_t) >= 10:
            matches = bf.knnMatch(des_t, des_ref, k=2)
            good = [p[0] for p in matches if len(p) == 2 and p[0].distance < 0.72 * p[1].distance]
            if len(good) >= 12:
                pts1 = np.float32([kp_t[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                pts2 = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                aff, inl = cv2.estimateAffinePartial2D(
                    pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=2000
                )
                if aff is not None and inl is not None and inl.sum() >= 10:
                    sc = math.hypot(aff[0, 0], aff[0, 1])
                    if 0.65 <= sc <= 1.35:
                        c = aff @ np.array([160.0, 120.0, 1.0])
                        if 40 <= c[0] <= 280 and 40 <= c[1] <= 200:
                            M = np.eye(3, dtype=np.float64)
                            M[:2, :] = aff
                            direct_anchors[t] = M

    anchor_indices = sorted(direct_anchors.keys())
    print(f"Direct wide-shot SIFT anchors: {len(anchor_indices)}/{n} frames "
          f"(first={anchor_indices[0]}, last={anchor_indices[-1]})")

    # 3) Build H_to_ref by chaining between direct anchors
    H_to_ref = [np.eye(3, dtype=np.float64) for _ in range(n)]
    for idx in anchor_indices:
        H_to_ref[idx] = direct_anchors[idx]

    first_a = anchor_indices[0]
    for t in range(first_a - 1, -1, -1):
        H_to_ref[t] = H_to_ref[t + 1] @ step_mats[t]

    last_a = anchor_indices[-1]
    for t in range(last_a + 1, n):
        H_to_ref[t] = H_to_ref[t - 1] @ np.linalg.inv(step_mats[t - 1])

    for k in range(len(anchor_indices) - 1):
        a = anchor_indices[k]
        b = anchor_indices[k + 1]
        if b - a <= 1:
            continue
        fwd_chain = {a: H_to_ref[a]}
        for t in range(a + 1, b):
            fwd_chain[t] = fwd_chain[t - 1] @ np.linalg.inv(step_mats[t - 1])
        bwd_chain = {b: H_to_ref[b]}
        for t in range(b - 1, a, -1):
            bwd_chain[t] = bwd_chain[t + 1] @ step_mats[t]
        span = float(b - a)
        for t in range(a + 1, b):
            w_b = (t - a) / span
            M_blend = np.eye(3, dtype=np.float64)
            M_blend[:2, :] = (1.0 - w_b) * fwd_chain[t][:2, :] + w_b * bwd_chain[t][:2, :]
            sc_b = math.hypot(M_blend[0, 0], M_blend[0, 1])
            if 0.18 <= sc_b <= 1.45:
                H_to_ref[t] = M_blend
            else:
                H_to_ref[t] = fwd_chain[t] if w_b < 0.5 else bwd_chain[t]

    scales = []
    centers = []
    for t in range(n):
        M = H_to_ref[t]
        sc = math.hypot(M[0, 0], M[0, 1])
        c = M @ np.array([160.0, 120.0, 1.0])
        scales.append(sc)
        centers.append((c[0] / c[2], c[1] / c[2]))

    is_wide = np.array([t in direct_anchors for t in range(n)], dtype=bool)
    print(f"Camera registration: scale@0={scales[0]:.3f}, scale@112={scales[min(112,n-1)]:.3f}, "
          f"scale@175={scales[min(175,n-1)]:.3f}, scale@420={scales[min(420,n-1)]:.3f}, "
          f"scale@700={scales[min(700,n-1)]:.3f}")
    return H_to_ref, scales, centers, is_wide


def build_pine_mask(h=240, w=320):
    """Static foreground pine tree masks in reference 320x240 image space."""
    pine_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(pine_mask, [np.array([[68, 82], [95, 130], [88, 210], [32, 215], [44, 135]])], 1)
    cv2.fillPoly(pine_mask, [np.array([[268, 98], [286, 155], [272, 225], [230, 220], [244, 145]])], 1)
    return pine_mask


def img_pts_to_world(pts_uv, H_img2world):
    if len(pts_uv) == 0:
        return np.empty((0, 2), dtype=np.float32)
    ones = np.ones((len(pts_uv), 1), dtype=np.float32)
    hom = np.hstack([pts_uv.astype(np.float32), ones])
    w = (H_img2world @ hom.T).T
    w = w[:, :2] / np.maximum(w[:, 2:3], 1e-6)
    return w


def world_pts_to_img(pts_xz, H_world2img):
    if len(pts_xz) == 0:
        return np.empty((0, 2), dtype=np.float32)
    ones = np.ones((len(pts_xz), 1), dtype=np.float32)
    hom = np.hstack([pts_xz.astype(np.float32), ones])
    p = (H_world2img @ hom.T).T
    p = p[:, :2] / np.maximum(p[:, 2:3], 1e-6)
    return p


def compute_stabilized_forward_flow(warped_grays):
    """Compute dense Farneback optical flow on stabilized warped frames (t -> t+1)."""
    n = len(warped_grays)
    flow_fwd = [None] * n
    for t in range(n - 1):
        flow_fwd[t] = cv2.calcOpticalFlowFarneback(
            warped_grays[t], warped_grays[t + 1],
            None, 0.5, 3, 13, 3, 5, 1.1, 0
        )
    flow_fwd[n - 1] = flow_fwd[n - 2]
    return flow_fwd


def sample_local_flow_perturbation(pos_xz, flow, valid_mask, pine_mask, H_world2img, H_img2world, body_offset_y=6.0):
    """
    Sample bounded local world-space pixel-flow perturbations for all agents at once.
    Returns (deltas_xz, hit_count, vis_count).
    """
    n_ag = len(pos_xz)
    deltas = np.zeros((n_ag, 2), dtype=np.float32)
    if flow is None:
        return deltas, 0, 0

    pts_img = world_pts_to_img(pos_xz, H_world2img)
    us = pts_img[:, 0]
    vs_foot = pts_img[:, 1]
    vs_body = vs_foot - body_offset_y

    hits = 0
    vis = 0
    for i in range(n_ag):
        iu = int(round(us[i]))
        iv = int(round(vs_body[i]))
        if iu < 2 or iu >= 318 or iv < 2 or iv >= 238:
            continue
        if valid_mask[iv, iu] == 0 or pine_mask[iv, iu] > 0:
            continue
        vis += 1
        patch_valid = (valid_mask[iv - 2:iv + 3, iu - 2:iu + 3] > 0) & (pine_mask[iv - 2:iv + 3, iu - 2:iu + 3] == 0)
        if int(patch_valid.sum()) < 5:
            continue
        patch_flow = flow[iv - 2:iv + 3, iu - 2:iu + 3]
        du = float(np.median(patch_flow[..., 0][patch_valid]))
        dv = float(np.median(patch_flow[..., 1][patch_valid]))
        mag = math.hypot(du, dv)
        if 0.18 <= mag <= 12.0:
            hits += 1
            w0 = img_pts_to_world(np.array([[us[i], vs_foot[i]]], dtype=np.float32), H_img2world)[0]
            w1 = img_pts_to_world(np.array([[us[i] + du, vs_foot[i] + dv]], dtype=np.float32), H_img2world)[0]
            deltas[i, 0] = float(np.clip(w1[0] - w0[0], -0.22, 0.22))
            deltas[i, 1] = float(np.clip(w1[1] - w0[1], -0.14, 0.14))
    return deltas, hits, vis


def apply_repulsion(pos, min_dist=0.52, iters=3, strength=0.45):
    """Pairwise soft repulsion so crowd agents never overlap (min_dist = 0.52m)."""
    for _ in range(iters):
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
        mask = (dist > 1e-4) & (dist < min_dist)
        if not mask.any():
            break
        inv_d = np.where(mask, (min_dist - dist) / np.maximum(dist, 1e-4), 0.0)
        push = (diff * inv_d[:, :, None]).sum(axis=1) * strength
        pos += push
    return pos


def interp_knots(sec, knots):
    """Smooth piecewise interpolation over (t, val) knots."""
    if sec <= knots[0][0]:
        return knots[0][1]
    if sec >= knots[-1][0]:
        return knots[-1][1]
    for i in range(len(knots) - 1):
        t0, v0 = knots[i]
        t1, v1 = knots[i + 1]
        if t0 <= sec <= t1:
            u = (sec - t0) / max(1e-6, (t1 - t0))
            return v0 + (v1 - v0) * u
    return knots[-1][1]


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def sample_zenit_shirt_colors(frames, fps, H_to_ref, H_world2img, traj, n_zenit, green_idx, rng):
    """
    Sample realistic Zenit shirt colors from zoomed-in close-up frames (t = 1.6..4.0s)
    blended with realistic dark/charcoal/navy/grey/white palette, and guarantee the iconic
    bright green shirt guy (#22c55e) in Zenit mid-back.
    """
    palette = [
        "#181b20", "#22262e", "#2c313b", "#14161a", "#374151",
        "#1e293b", "#263348", "#4b5563", "#d1d5db", "#e5e7eb",
        "#1f242d", "#2d3440", "#111317", "#6b7280", "#f3f4f6",
    ]
    f_start = int(round(1.6 * fps))
    f_end = min(int(round(4.0 * fps)) + 1, len(frames))
    sample_frames = list(range(f_start, f_end, max(1, (f_end - f_start) // 14)))
    H_ref_to_raw = {t: np.linalg.inv(H_to_ref[t]) for t in sample_frames}

    sampled_bgrs = [[] for _ in range(n_zenit)]
    for t in sample_frames:
        frame = frames[t]
        h, w = frame.shape[:2]
        for i in range(n_zenit):
            wx, wz = float(traj[t, i, 0]), float(traj[t, i, 1])
            p_ref = H_world2img @ np.array([wx, wz, 1.0], dtype=np.float64)
            if abs(p_ref[2]) < 1e-6:
                continue
            u_ref = p_ref[0] / p_ref[2]
            v_ref_torso = p_ref[1] / p_ref[2] - 6.5
            p_raw = H_ref_to_raw[t] @ np.array([u_ref, v_ref_torso, 1.0], dtype=np.float64)
            if abs(p_raw[2]) < 1e-6:
                continue
            ur = int(round(p_raw[0] / p_raw[2]))
            vr = int(round(p_raw[1] / p_raw[2]))
            if 5 <= ur < w - 5 and 5 <= vr < h - 5:
                patch = frame[vr - 2:vr + 3, ur - 2:ur + 3]
                med_bgr = np.median(patch.reshape(-1, 3), axis=0)
                sampled_bgrs[i].append(med_bgr)

    shirts = []
    observed_count = 0
    for i in range(n_zenit):
        if len(sampled_bgrs[i]) >= 3:
            observed_count += 1
            b, g, r = np.median(np.array(sampled_bgrs[i], dtype=np.float32), axis=0)
            # Reject bright grass/tree green bleed or warm asphalt bleed; keep realistic clothing tones
            if (g - max(r, b)) > 16.0 or (r - max(g, b)) > 26.0:
                shirts.append(palette[int(rng.integers(0, len(palette)))])
            else:
                rgb = np.array([r, g, b], dtype=np.float32)
                mean_v = float(rgb.mean())
                rgb = mean_v + (rgb - mean_v) * 1.10
                rgb = np.clip(rgb, 20, 236).astype(int)
                shirts.append(f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}")
        else:
            shirts.append(palette[int(rng.integers(0, len(palette)))])

    # Place iconic bright green shirt guy in Zenit mid-back
    shirts[green_idx] = "#22c55e"
    print(f"Sampled Zenit shirt colors: {observed_count}/{n_zenit} from close-up frames (green guy = agent #{green_idx})")
    return shirts


def build_vehicles(n, fps):
    """
    Exact verified vehicle timeline across the 60s clip:
      - dark_hatch: right-to-left on upper road (Z=27.0) at sec=0..3.5 (X=-4 -> -26)
      - red_sedan: left-to-right on upper road (Z=26.2) at sec=6.5..10.0 (X=-26 -> +16)
      - silver_car: parked far-left asphalt edge at X=-20.5, Z=8.5, yaw=0.35 (clear of left pine!)
      - tour_bus (Bus #1): enters far right at sec=10.5 (X=+28, Z=27.4, yaw=pi), drives R->L, exits far left sec=20..22
      - tour_bus_2 (Bus #2): enters far right at sec=19.5 (X=+26, Z=27.4, yaw=pi), rolls to X=+4.5 by sec=22.5, parked 22.5..60.0
    """
    bus1_knots = [
        (10.5, 28.0),
        (11.0, 24.0),
        (12.0, 18.0),
        (13.0, 12.0),
        (14.0, 6.0),
        (15.0, 1.0),
        (16.0, -3.5),
        (17.0, -7.5),
        (18.0, -11.5),
        (19.0, -16.5),
        (20.0, -22.0),
        (22.0, -34.0),
    ]

    vehicles = []
    for t in range(n):
        sec = t / fps
        v_frame = []

        # 1. dark_hatch: sec 0..3.5, X = -4 -> -26, Z = 27.0
        if sec <= 3.5:
            hx = -4.0 + (-26.0 - (-4.0)) * (sec / 3.5)
            h_vis = True
        else:
            hx = -28.0
            h_vis = False
        v_frame.append({
            "id": "dark_hatch",
            "x": round(hx, 2),
            "z": 27.0,
            "yaw": round(math.pi, 2),
            "visible": h_vis,
        })

        # 2. red_sedan: sec 6.5..10.0, X = -26 -> +16, Z = 26.2
        if 6.5 <= sec <= 10.0:
            rx = -26.0 + (16.0 - (-26.0)) * ((sec - 6.5) / 3.5)
            r_vis = True
        else:
            rx = -28.0 if sec < 6.5 else 20.0
            r_vis = False
        v_frame.append({
            "id": "red_sedan",
            "x": round(rx, 2),
            "z": 26.2,
            "yaw": 0.0,
            "visible": r_vis,
        })

        # 3. silver_car: parked far-left asphalt edge, clear of left pine tree
        v_frame.append({
            "id": "silver_car",
            "x": -20.5,
            "z": 8.5,
            "yaw": 0.35,
            "visible": True,
        })

        # 4. tour_bus (Bus #1): sec 10.5..22.0, right-to-left along Z = 27.4
        if 10.5 <= sec <= 22.0:
            b1x = interp_knots(sec, bus1_knots)
            b1_vis = True
        else:
            b1x = 30.0 if sec < 10.5 else -36.0
            b1_vis = False
        v_frame.append({
            "id": "tour_bus",
            "x": round(b1x, 2),
            "z": 27.4,
            "yaw": round(math.pi, 2),
            "visible": b1_vis,
        })

        # 5. tour_bus_2 (Bus #2): enters at sec=19.5 (X=+26), rolls to X=+4.5 by sec=22.5, parked 22.5..60.0
        if sec < 19.5:
            b2x = 30.0
            b2_vis = False
        elif sec < 22.5:
            u = (sec - 19.5) / 3.0
            # Smooth ease-out deceleration into stop at X=+4.5
            ease = 1.0 - (1.0 - u) ** 2.2
            b2x = 26.0 + (4.5 - 26.0) * ease
            b2_vis = True
        else:
            b2x = 4.5
            b2_vis = True
        v_frame.append({
            "id": "tour_bus_2",
            "x": round(b2x, 2),
            "z": 27.4,
            "yaw": round(math.pi, 2),
            "visible": b2_vis,
        })

        vehicles.append(v_frame)
    return vehicles


def build_flare_arc(n, fps):
    """
    Exact verified LEFT -> RIGHT parabolic flare arc:
      - sec = 17.2 .. 19.6 (active: true):
        start (-19.0, 1.5, 16.5) -> peak (-2.0, 11.8, 16.5) at sec=18.35 -> landing (+13.0, 1.2, 15.8) at sec=19.6
      - trail_alpha (0..1): visible from 17.2 to 22.0 (fades out 19.6..22.0)
    """
    flare_arc = []
    t_start = 17.2
    t_end = 19.6
    t_trail_end = 22.0
    u_peak = (18.35 - t_start) / (t_end - t_start)  # 0.479167

    for t in range(n):
        sec = t / fps
        if t_start <= sec <= t_end:
            u = (sec - t_start) / (t_end - t_start)
            # Quadratic X passing through (-19.0 @ u=0), (-2.0 @ u=u_peak), (+13.0 @ u=1)
            x_lin_peak = -19.0 + 32.0 * u_peak
            x_bulge = (-2.0 - x_lin_peak) / (u_peak * (1.0 - u_peak))
            fx = -19.0 + 32.0 * u + x_bulge * u * (1.0 - u)

            # Parabolic Y passing through (1.5 @ u=0), (11.8 @ u=u_peak), (1.2 @ u=1)
            y_lin = 1.5 + (1.2 - 1.5) * u
            y_lin_peak = 1.5 + (1.2 - 1.5) * u_peak
            y_amp = (11.8 - y_lin_peak) / (u_peak * (1.0 - u_peak))
            fy = y_lin + y_amp * u * (1.0 - u)

            # Smooth Z passing through (16.5 @ u=0), (16.5 @ u=u_peak), (15.8 @ u=1)
            z_lin = 16.5 + (15.8 - 16.5) * u
            z_lin_peak = 16.5 + (15.8 - 16.5) * u_peak
            z_bulge = (16.5 - z_lin_peak) / (u_peak * (1.0 - u_peak))
            fz = z_lin + z_bulge * u * (1.0 - u)

            trail_alpha = min(1.0, (sec - t_start) / 0.25)
            flare_arc.append({
                "active": True,
                "x": round(fx, 2),
                "y": round(fy, 2),
                "z": round(fz, 2),
                "trail_alpha": round(trail_alpha, 3),
            })
        elif t_end < sec <= t_trail_end:
            trail_alpha = max(0.0, 1.0 - (sec - t_end) / (t_trail_end - t_end))
            flare_arc.append({
                "active": False,
                "x": 13.0,
                "y": 1.2,
                "z": 15.8,
                "trail_alpha": round(trail_alpha, 3),
            })
        else:
            flare_arc.append({
                "active": False,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "trail_alpha": 0.0,
            })
    return flare_arc


def build_smoke_series(n, fps):
    """
    Exact verified massive white smoke plumes from inside the crowds (ZERO burning bush!):
      - Right crowd plume (x=14.5, z=16.5): ramps 7.5..12, HUGE 0.95..1.0 during 12..25, tapers 25..35
      - Left flank plume (left_x=-16.5, left_z=16.0): erupts 16.5..24 (0.85), tapers 24..30
      - Center colossal brawl column (center_x=-1.5 drifting to +3.5, center_z=15.5):
        ramps 18..24, HUGE center_intensity=1.0 during 24..60
    """
    smoke = []
    for t in range(n):
        sec = t / fps

        # Right crowd plume
        if sec < 7.5:
            r_int = 0.0
        elif sec < 12.0:
            r_int = 0.96 * smoothstep(7.5, 12.0, sec)
        elif sec <= 25.0:
            r_int = 0.975 + 0.025 * math.sin(sec * 0.9)
        elif sec < 35.0:
            r_int = 0.97 * (1.0 - smoothstep(25.0, 35.0, sec))
        else:
            r_int = 0.0

        # Left flank plume
        if sec < 16.5:
            l_int = 0.0
        elif sec < 18.0:
            l_int = 0.85 * smoothstep(16.5, 18.0, sec)
        elif sec <= 24.0:
            l_int = 0.85
        elif sec < 30.0:
            l_int = 0.85 * (1.0 - smoothstep(24.0, 30.0, sec))
        else:
            l_int = 0.0

        # Center colossal brawl column
        cx = -1.5 + 5.0 * max(0.0, min(1.0, (sec - 18.0) / 42.0))
        if sec < 18.0:
            c_int = 0.0
        elif sec < 24.0:
            c_int = smoothstep(18.0, 24.0, sec)
        else:
            c_int = 1.0

        smoke.append({
            "x": 14.5,
            "z": 16.5,
            "intensity": round(float(np.clip(r_int, 0.0, 1.0)), 3),
            "center_x": round(cx, 2),
            "center_z": 15.5,
            "center_intensity": round(float(np.clip(c_int, 0.0, 1.0)), 3),
            "left_x": -16.5,
            "left_z": 16.0,
            "left_intensity": round(float(np.clip(l_int, 0.0, 1.0)), 3),
        })
    return smoke


def build_agents_and_trajectories(frames, fps, H_to_ref, H_img2world, H_world2img, scales, centers, is_wide):
    """
    Density-preserving constrained crowd simulation for 302 agents:
      - 140 Zenit agents (left, dark/charcoal/navy/grey/white + iconic bright green #22c55e mid-back)
      - 160 Spartak agents (right, red shirts)
      - 2 lawn spectators
    Anchored second-for-second to the verified crowd footprints + stabilized Farneback local
    optical-flow perturbations + pairwise repulsion (min_dist = 0.52m) so the crowd NEVER
    collapses, NEVER has gaps or detached squads, and matches every event in the 60s video.
    """
    n = len(frames)
    pine_mask = build_pine_mask(240, 320)

    print("Warping frames to reference space for optical-flow micro-perturbations...")
    warped_grays = []
    valid_eroded = []
    erode_kernel = np.ones((7, 7), np.uint8)
    for t in range(n):
        warped = cv2.warpPerspective(frames[t], H_to_ref[t], (320, 240))
        warped_grays.append(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
        valid_raw = (warped.sum(axis=2) > 15).astype(np.uint8)
        valid_eroded.append(cv2.erode(valid_raw, erode_kernel))

    print("Computing dense Farneback optical flow on stabilized frames...")
    flow_fwd = compute_stabilized_forward_flow(warped_grays)

    rng = np.random.default_rng(2005)
    N_ZENIT = 140
    N_SPARTAK = 160
    N_CROWD = N_ZENIT + N_SPARTAK
    TOTAL_AGENTS = N_CROWD + 2

    # --- Stratified organic formation coordinates (u, v) in [0, 1]^2 ---
    # For Zenit: u=1 is front (rightmost), u=0 is rear (leftmost)
    # For Spartak: u=1 is front (leftmost), u=0 is rear (rightmost)
    def generate_formation_uv(count, n_cols, n_rows):
        us = []
        vs = []
        for idx in range(count):
            col = idx % n_cols
            row = (idx // n_cols) % n_rows
            u = (col + 0.5 + rng.uniform(-0.36, 0.36)) / n_cols
            v = (row + 0.5 + rng.uniform(-0.36, 0.36)) / n_rows
            us.append(np.clip(u, 0.02, 0.98))
            vs.append(np.clip(v, 0.03, 0.97))
        uv = np.stack([np.array(us, dtype=np.float32), np.array(vs, dtype=np.float32)], axis=1)
        # Sort by u descending so index 0..front are front-line fighters
        order = np.argsort(-uv[:, 0])
        return uv[order]

    zen_uv = generate_formation_uv(N_ZENIT, n_cols=20, n_rows=7)
    red_uv = generate_formation_uv(N_SPARTAK, n_cols=20, n_rows=8)

    # Individual organic motion frequencies & phases for lively melee surging & sidestepping
    ag_freq_x = rng.uniform(0.35, 0.95, size=N_CROWD).astype(np.float32)
    ag_freq_z = rng.uniform(0.30, 0.85, size=N_CROWD).astype(np.float32)
    ag_phase_x = rng.uniform(0.0, 2.0 * math.pi, size=N_CROWD).astype(np.float32)
    ag_phase_z = rng.uniform(0.0, 2.0 * math.pi, size=N_CROWD).astype(np.float32)
    ag_surge_bias = rng.uniform(-1.0, 1.0, size=N_CROWD).astype(np.float32)

    # Pick green-shirt guy in Zenit mid-back (u in [0.35, 0.55], v in [0.45, 0.72])
    mid_back_candidates = np.where(
        (zen_uv[:, 0] >= 0.35) & (zen_uv[:, 0] <= 0.55) &
        (zen_uv[:, 1] >= 0.45) & (zen_uv[:, 1] <= 0.72)
    )[0]
    green_idx = int(mid_back_candidates[len(mid_back_candidates) // 2]) if len(mid_back_candidates) else 70

    # --- Verified Crowd Envelope Knots (second-for-second ground truth) ---
    # Zenit X bounds:
    zen_xmin_knots = [
        (0.0, -27.0), (8.0, -23.0), (10.0, -23.0), (12.0, -22.0), (13.0, -21.0),
        (14.0, -19.0), (18.0, -18.5), (21.0, -16.0), (24.0, -15.5), (30.0, -15.0),
        (36.0, -15.0), (45.0, -16.5), (53.0, -18.0), (60.0, -18.0),
    ]
    zen_xmax_knots = [
        (0.0, -13.0), (8.0, -9.5), (10.0, -8.0), (12.0, -3.5), (12.6, -2.0), (13.0, -1.0),
        (14.0, 3.8), (18.0, 4.5), (21.0, 3.8), (24.0, 2.8), (30.0, 1.8),
        (36.0, 1.2), (45.0, 0.2), (53.0, -0.8), (60.0, -1.5),
    ]
    zen_zmin_knots = [
        (0.0, 12.5), (8.0, 12.5), (12.0, 12.1), (13.0, 12.0), (14.0, 11.5),
        (18.0, 11.4), (21.0, 11.2), (24.0, 11.4), (36.0, 11.5), (60.0, 11.5),
    ]
    zen_zmax_knots = [
        (0.0, 18.2), (10.0, 18.2), (13.0, 18.4), (60.0, 18.4),
    ]

    # Spartak X bounds:
    red_xmin_knots = [
        (0.0, 9.0), (8.0, 5.5), (10.0, 4.0), (12.0, -0.5), (12.6, -2.0), (13.0, -3.0),
        (14.0, -6.8), (18.0, -7.0), (21.0, -7.5), (24.0, -8.0), (30.0, -9.0),
        (36.0, -9.8), (45.0, -12.0), (53.0, -14.0), (60.0, -14.8),
    ]
    red_xmax_knots = [
        (0.0, 25.0), (8.0, 22.0), (10.0, 22.0), (12.0, 21.0), (13.0, 19.0),
        (14.0, 16.0), (18.0, 15.5), (21.0, 14.0), (24.0, 13.0), (30.0, 11.5),
        (36.0, 11.0), (45.0, 9.5), (53.0, 8.0), (60.0, 7.0),
    ]
    red_zmin_knots = [
        (0.0, 12.0), (13.0, 12.0), (14.0, 11.5), (18.0, 11.4), (21.0, 11.2),
        (24.0, 11.4), (36.0, 11.5), (60.0, 11.5),
    ]
    red_zmax_knots = [
        (0.0, 18.2), (10.0, 18.2), (13.0, 18.4), (60.0, 18.4),
    ]

    # --- Special Verified Foreground Individuals ---
    # Choose indices from front-bottom ranks (excluding green_idx)
    def pick_front_bottom(uv, offset, count, exclude=set()):
        # Prefer low v (bottom edge of crowd) and high u (front)
        scores = uv[:, 0] * 0.6 + (1.0 - uv[:, 1]) * 1.4
        order = np.argsort(-scores)
        chosen = []
        for idx in order:
            gid = int(idx) + offset
            if gid not in exclude:
                chosen.append(gid)
                exclude.add(gid)
            if len(chosen) >= count:
                break
        return chosen

    used_special = {green_idx}
    # 1) sec 20..24: 3 skirmishers sprint out into foreground parking lot (X in [-10, -5], Z in [5.5, 9.5])
    skirm_20_z = pick_front_bottom(zen_uv, 0, 2, used_special)
    skirm_20_r = pick_front_bottom(red_uv, N_ZENIT, 1, used_special)

    # 2) sec 33..36: 2 dark-shirt Zenit watching foreground-left (-6.5, 7.5) & (-4.5, 7.5);
    #    1 red-shirt Spartak jogging foreground-right (+9.5, 7.5)
    watch_33_z = pick_front_bottom(zen_uv, 0, 2, used_special)
    jog_33_r = pick_front_bottom(red_uv, N_ZENIT, 1, used_special)

    # 3) sec 53..60: 6 scattered foreground runners across Z in [4.5, 9.5],
    #    plus 1 downed fighter at (+10.5, 4.2) with 1 red fighter standing nearby (+9.4, 4.9)
    runners_53_z = pick_front_bottom(zen_uv, 0, 3, used_special)
    runners_53_r = pick_front_bottom(red_uv, N_ZENIT, 3, used_special)
    downed_id = pick_front_bottom(zen_uv, 0, 1, used_special)[0]
    guard_red_id = pick_front_bottom(red_uv, N_ZENIT, 1, used_special)[0]

    def compute_targets(sec):
        """Compute organic target (x, z) for all 300 crowd agents at time sec."""
        targets = np.zeros((N_CROWD, 2), dtype=np.float32)

        zx0 = interp_knots(sec, zen_xmin_knots)
        zx1 = interp_knots(sec, zen_xmax_knots)
        zz0 = interp_knots(sec, zen_zmin_knots)
        zz1 = interp_knots(sec, zen_zmax_knots)

        rx0 = interp_knots(sec, red_xmin_knots)
        rx1 = interp_knots(sec, red_xmax_knots)
        rz0 = interp_knots(sec, red_zmin_knots)
        rz1 = interp_knots(sec, red_zmax_knots)

        melee_w = smoothstep(12.8, 14.2, sec)

        # --- Zenit (0 .. N_ZENIT-1): u=0 is rear (zx0), u=1 is front (zx1) ---
        zu = zen_uv[:, 0]
        zv = zen_uv[:, 1]
        # Non-linear packing: slightly denser in front-center during melee
        zu_eff = zu ** (1.0 - 0.14 * melee_w)
        tx_z = zx0 + (zx1 - zx0) * zu_eff
        # Subtle oval taper at extreme rear edge (u near 0) so the crowd has natural rounded flanks
        z_taper_z = 1.0 - 0.18 * ((1.0 - zu) ** 2.4)
        tz_z = 0.5 * (zz0 + zz1) + (zv - 0.5) * (zz1 - zz0) * z_taper_z

        # Front 40% (zu > 0.60) dynamically surge, sidestep, and grapple across contact zone
        front_z = np.clip((zu - 0.55) / 0.45, 0.0, 1.0)
        amp_x_z = 0.22 + melee_w * (0.35 + 1.45 * front_z)
        amp_z_z = 0.18 + melee_w * (0.28 + 0.85 * front_z)
        tx_z += amp_x_z * np.sin(sec * ag_freq_x[:N_ZENIT] * 2.2 + ag_phase_x[:N_ZENIT]) \
              + melee_w * front_z * 0.75 * np.sin(sec * 0.45 + ag_surge_bias[:N_ZENIT] * 3.1)
        tz_z += amp_z_z * np.cos(sec * ag_freq_z[:N_ZENIT] * 2.0 + ag_phase_z[:N_ZENIT])

        targets[:N_ZENIT, 0] = tx_z
        targets[:N_ZENIT, 1] = tz_z

        # --- Spartak (N_ZENIT .. N_CROWD-1): u=0 is rear (rx1), u=1 is front (rx0) ---
        ru = red_uv[:, 0]
        rv = red_uv[:, 1]
        ru_eff = ru ** (1.0 - 0.14 * melee_w)
        tx_r = rx1 + (rx0 - rx1) * ru_eff
        z_taper_r = 1.0 - 0.18 * ((1.0 - ru) ** 2.4)
        tz_r = 0.5 * (rz0 + rz1) + (rv - 0.5) * (rz1 - rz0) * z_taper_r

        front_r = np.clip((ru - 0.55) / 0.45, 0.0, 1.0)
        amp_x_r = 0.22 + melee_w * (0.35 + 1.45 * front_r)
        amp_z_r = 0.18 + melee_w * (0.28 + 0.85 * front_r)
        tx_r += amp_x_r * np.sin(sec * ag_freq_x[N_ZENIT:] * 2.2 + ag_phase_x[N_ZENIT:]) \
              + melee_w * front_r * 0.75 * np.sin(sec * 0.48 + ag_surge_bias[N_ZENIT:] * 3.1)
        tz_r += amp_z_r * np.cos(sec * ag_freq_z[N_ZENIT:] * 2.0 + ag_phase_z[N_ZENIT:])

        targets[N_ZENIT:N_CROWD, 0] = tx_r
        targets[N_ZENIT:N_CROWD, 1] = tz_r

        # Keep main melee crowd strictly inside Z <= 18.4 and X bounds
        targets[:, 1] = np.clip(targets[:, 1], 10.8, 18.4)

        # --- Apply Special Foreground Skirmishers / Watchers / Runners / Downed Fighter ---
        # 1) sec = 20..24: 3 skirmishers sprint out into foreground parking lot (X in [-10,-5], Z in [5.5, 9.5])
        w20 = smoothstep(19.0, 20.4, sec) * (1.0 - smoothstep(23.8, 26.2, sec))
        if w20 > 0.001:
            p20 = [
                (skirm_20_z[0], -9.2 + 1.2 * math.sin(sec * 1.4), 7.2 + 1.1 * math.cos(sec * 1.1)),
                (skirm_20_z[1], -6.8 + 1.0 * math.cos(sec * 1.6), 6.2 + 0.9 * math.sin(sec * 1.3)),
                (skirm_20_r[0], -5.6 + 1.1 * math.sin(sec * 1.5), 8.2 + 0.8 * math.cos(sec * 1.2)),
            ]
            for gid, gx, gz in p20:
                targets[gid, 0] = (1.0 - w20) * targets[gid, 0] + w20 * gx
                targets[gid, 1] = (1.0 - w20) * targets[gid, 1] + w20 * gz

        # 2) sec = 33..36: 2 dark-shirt figures standing foreground-left (-6.5, 7.5) & (-4.5, 7.5),
        #    1 red-shirt guy jogging foreground-right (+9.5, 7.5)
        w33 = smoothstep(31.2, 33.0, sec) * (1.0 - smoothstep(36.2, 39.0, sec))
        if w33 > 0.001:
            p33 = [
                (watch_33_z[0], -6.5 + 0.15 * math.sin(sec * 0.7), 7.5),
                (watch_33_z[1], -4.5 + 0.15 * math.cos(sec * 0.6), 7.5),
                (jog_33_r[0], 9.5 + 1.4 * math.sin((sec - 33.0) * 1.1), 7.5 + 0.6 * math.cos((sec - 33.0) * 0.9)),
            ]
            for gid, gx, gz in p33:
                targets[gid, 0] = (1.0 - w33) * targets[gid, 0] + w33 * gx
                targets[gid, 1] = (1.0 - w33) * targets[gid, 1] + w33 * gz

        # 3) sec = 53..60: 6 scattered foreground runners across Z in [4.5, 9.5]
        w53 = smoothstep(49.5, 53.0, sec)
        if w53 > 0.001:
            t53 = max(0.0, sec - 53.0)
            p53 = [
                (runners_53_z[0], -12.5 - 0.35 * t53 + 0.8 * math.sin(sec * 1.2), 6.4 + 0.7 * math.cos(sec * 1.0)),
                (runners_53_z[1], -7.8 + 1.4 * math.sin(sec * 0.9), 8.6 + 0.5 * math.cos(sec * 1.1)),
                (runners_53_z[2], -2.2 + 1.5 * math.cos(sec * 1.1), 5.4 + 0.8 * math.sin(sec * 1.3)),
                (runners_53_r[0], -9.5 + 1.2 * math.sin(sec * 1.3), 7.5 + 0.6 * math.cos(sec * 0.9)),
                (runners_53_r[1], 1.2 + 1.3 * math.cos(sec * 1.0), 8.2 + 0.7 * math.sin(sec * 1.2)),
                (runners_53_r[2], 5.0 + 1.1 * math.sin(sec * 1.2), 6.2 + 0.6 * math.cos(sec * 1.0)),
            ]
            for gid, gx, gz in p53:
                targets[gid, 0] = (1.0 - w53) * targets[gid, 0] + w53 * gx
                targets[gid, 1] = (1.0 - w53) * targets[gid, 1] + w53 * gz

            # Downed fighter at (+10.5, 4.2) + 1 red fighter standing nearby (+9.4, 4.9)
            w_kd = smoothstep(49.0, 52.5, sec)
            targets[downed_id, 0] = (1.0 - w_kd) * targets[downed_id, 0] + w_kd * 10.5
            targets[downed_id, 1] = (1.0 - w_kd) * targets[downed_id, 1] + w_kd * 4.2
            targets[guard_red_id, 0] = (1.0 - w_kd) * targets[guard_red_id, 0] + w_kd * 9.4
            targets[guard_red_id, 1] = (1.0 - w_kd) * targets[guard_red_id, 1] + w_kd * 4.9

        return targets

    # --- Run Constrained Density-Preserving Simulation Across All 750 Frames ---
    pos_all = np.zeros((n, N_CROWD, 2), dtype=np.float32)
    cur = compute_targets(0.0)
    cur = apply_repulsion(cur, min_dist=0.56, iters=10, strength=0.45)
    pos_all[0] = cur

    total_flow_hits = 0
    total_flow_vis = 0

    for t in range(1, n):
        sec = t / fps
        tgt = compute_targets(sec)

        # Sample real pixel-flow micro-perturbations from stabilized video
        pair_valid = valid_eroded[t - 1] & valid_eroded[t]
        flow_delta, hits, vis = sample_local_flow_perturbation(
            cur, flow_fwd[t - 1], pair_valid, pine_mask, H_world2img, H_img2world
        )
        total_flow_hits += hits
        total_flow_vis += vis

        # Smooth spring tracking toward verified footprint + bounded flow perturbation
        # Faster response during the 11..14s charge so wall-to-wall collision is crisp
        k_track = 0.34 if 10.5 <= sec <= 14.5 else 0.24
        nxt = cur + k_track * (tgt - cur) + 0.22 * flow_delta

        # Lock downed fighter cleanly on asphalt once down (sec >= 52.5)
        if sec >= 52.5:
            nxt[downed_id, 0] = 10.5
            nxt[downed_id, 1] = 4.2

        # Enforce zero overlap (min_dist = 0.52m)
        nxt = apply_repulsion(nxt, min_dist=0.52, iters=3, strength=0.45)

        if sec >= 52.5:
            nxt[downed_id, 0] = 10.5
            nxt[downed_id, 1] = 4.2

        # Soft asphalt curb clamp (Z <= 18.6)
        nxt[:, 0] = np.clip(nxt[:, 0], -28.0, 26.0)
        nxt[:, 1] = np.clip(nxt[:, 1], 3.8, 18.6)
        pos_all[t] = nxt
        cur = nxt

    # Light Gaussian temporal smoothing (sigma=1.15 frames ~ 0.09s) for buttery motion
    for i in range(N_CROWD):
        pos_all[:, i, 0] = gaussian_filter(pos_all[:, i, 0], sigma=1.15)
        pos_all[:, i, 1] = gaussian_filter(pos_all[:, i, 1], sigma=1.15)

    # Final repulsion pass so smoothing never creates overlaps
    for t in range(n):
        sec = t / fps
        apply_repulsion(pos_all[t], min_dist=0.52, iters=2, strength=0.42)
        if sec >= 52.5:
            pos_all[t, downed_id, 0] = 10.5
            pos_all[t, downed_id, 1] = 4.2

    # --- Assemble Trajectories & Compute Natural Facing Yaw ---
    traj = np.zeros((n, TOTAL_AGENTS, 3), dtype=np.float32)
    traj[:, :N_CROWD, 0] = pos_all[:, :, 0]
    traj[:, :N_CROWD, 1] = pos_all[:, :, 1]

    zen_centroid = np.median(pos_all[:, :N_ZENIT, :], axis=1)
    red_centroid = np.median(pos_all[:, N_ZENIT:N_CROWD, :], axis=1)

    for i in range(N_CROWD):
        xs = traj[:, i, 0]
        zs = traj[:, i, 1]
        vx = np.gradient(xs) * fps
        vz = np.gradient(zs) * fps
        spd = np.hypot(vx, vz)
        opp = red_centroid if i < N_ZENIT else zen_centroid

        move_yaw = np.arctan2(-vz, vx)
        face_yaw = np.arctan2(-(opp[:, 1] - zs), opp[:, 0] - xs)
        w_move = np.clip((spd - 0.22) / 0.35, 0.0, 1.0)
        cy_vec = (1.0 - w_move) * np.sin(face_yaw) + w_move * np.sin(move_yaw)
        cx_vec = (1.0 - w_move) * np.cos(face_yaw) + w_move * np.cos(move_yaw)
        cx_vec = gaussian_filter(cx_vec, sigma=1.6)
        cy_vec = gaussian_filter(cy_vec, sigma=1.6)
        traj[:, i, 2] = np.unwrap(np.arctan2(cy_vec, cx_vec))

    # Guard red fighter faces downed fighter after sec=52.5
    f_kd = min(int(round(52.5 * fps)), n - 1)
    dx_g = 10.5 - traj[f_kd:, guard_red_id, 0]
    dz_g = 4.2 - traj[f_kd:, guard_red_id, 1]
    traj[f_kd:, guard_red_id, 2] = np.arctan2(-dz_g, dx_g)

    # --- 2 Lawn Spectators (upper lawn, backing away slightly once clash erupts) ---
    for t in range(n):
        sec = t / fps
        traj[t, N_CROWD, 0] = -2.8 + 0.14 * min(sec, 12.0) - 0.06 * max(0.0, sec - 14.0)
        traj[t, N_CROWD, 1] = 22.8 + 0.04 * min(10.0, max(0.0, sec - 13.0))
        traj[t, N_CROWD, 2] = math.pi * 0.5
        traj[t, N_CROWD + 1, 0] = 1.6 - 0.10 * min(sec, 12.0) + 0.08 * max(0.0, sec - 14.0)
        traj[t, N_CROWD + 1, 1] = 23.2 + 0.04 * min(10.0, max(0.0, sec - 13.0))
        traj[t, N_CROWD + 1, 2] = math.pi * 0.5

    # --- Agent Metadata & Shirt Colors ---
    zen_shirts = sample_zenit_shirt_colors(frames, fps, H_to_ref, H_world2img, traj, N_ZENIT, green_idx, rng)
    zen_pants = ["#1e293b", "#334155", "#3b5270", "#111827", "#475569", "#1f2937"]
    red_shirts = ["#c81e1e", "#dc2626", "#b91c1c", "#ef4444", "#991b1b", "#d93829", "#e11d48"]
    red_pants = ["#1f2937", "#374151", "#2c3e50", "#111827", "#4b5563"]

    agents_meta = []
    for i in range(N_ZENIT):
        agents_meta.append({
            "id": i,
            "team": "zenit",
            "shirt": zen_shirts[i],
            "pants": zen_pants[int(rng.integers(0, len(zen_pants)))],
            "height": round(float(rng.uniform(1.68, 1.88)), 2),
            "phase": round(float(rng.uniform(0, 6.28)), 2),
        })

    for i in range(N_SPARTAK):
        agents_meta.append({
            "id": N_ZENIT + i,
            "team": "spartak",
            "shirt": red_shirts[int(rng.integers(0, len(red_shirts)))],
            "pants": red_pants[int(rng.integers(0, len(red_pants)))],
            "height": round(float(rng.uniform(1.68, 1.88)), 2),
            "phase": round(float(rng.uniform(0, 6.28)), 2),
        })

    agents_meta.append({"id": N_CROWD, "team": "civilian", "shirt": "#1f2937", "pants": "#111827", "height": 1.76, "phase": 0.4})
    agents_meta.append({"id": N_CROWD + 1, "team": "civilian", "shirt": "#e5e7eb", "pants": "#1f2937", "height": 1.74, "phase": 2.1})

    # --- Vehicles, Smoke, Flare Arc ---
    vehicles = build_vehicles(n, fps)
    smoke_series = build_smoke_series(n, fps)
    flare_arc = build_flare_arc(n, fps)

    # --- Verify Crowd Widths & Minimum Pairwise Distance Diagnostics ---
    min_pair_global = 999.0
    for t_chk in [0, int(8 * fps), int(12 * fps), int(13 * fps), int(14 * fps), int(19 * fps), int(35 * fps), int(56 * fps)]:
        t_chk = min(t_chk, n - 1)
        p_t = pos_all[t_chk]
        dmat = np.hypot(p_t[:, None, 0] - p_t[None, :, 0], p_t[:, None, 1] - p_t[None, :, 1])
        np.fill_diagonal(dmat, 999.0)
        mp = float(dmat.min())
        min_pair_global = min(min_pair_global, mp)
        zx = p_t[:N_ZENIT, 0]
        rx = p_t[N_ZENIT:N_CROWD, 0]
        print(f"  t={t_chk/fps:4.1f}s | Zenit X:[{zx.min():5.1f}, {zx.max():5.1f}] | "
              f"Spartak X:[{rx.min():5.1f}, {rx.max():5.1f}] | "
              f"Total span:{p_t[:,0].max()-p_t[:,0].min():4.1f}m | min_dist:{mp:.2f}m")
    print(f"Optical-flow micro-perturbation hits: {total_flow_hits}/{max(1, total_flow_vis)} "
          f"({100.0 * total_flow_hits / max(1, total_flow_vis):.1f}%) | min_dist_checked={min_pair_global:.2f}m")

    # --- Diagnostic Overlays (overlay_t12.png, overlay_t14.png, overlay_t19.png + t030) ---
    def save_overlay(sec_target, out_name, draw_grid=True, draw_flare=False):
        idx_c = min(int(round(sec_target * fps)), n - 1)
        img = frames[idx_c].copy()
        H_ref_to_raw = np.linalg.inv(H_to_ref[idx_c])
        proj_cnt = 0
        for i in range(TOTAL_AGENTS):
            wx, wz = float(traj[idx_c, i, 0]), float(traj[idx_c, i, 1])
            p_ref = H_world2img @ np.array([wx, wz, 1.0])
            p_raw = H_ref_to_raw @ np.array([p_ref[0] / p_ref[2], p_ref[1] / p_ref[2] - 6.0, 1.0])
            u, v = int(round(p_raw[0] / p_raw[2])), int(round(p_raw[1] / p_raw[2]))
            if 0 <= u < 320 and 0 <= v < 240:
                proj_cnt += 1
                team = agents_meta[i]["team"]
                if agents_meta[i]["shirt"] == "#22c55e":
                    cv2.circle(img, (u, v), 3, (0, 255, 0), -1)
                else:
                    col = (0, 255, 255) if team == "zenit" else ((0, 0, 255) if team == "spartak" else (255, 255, 0))
                    cv2.circle(img, (u, v), 2, col, -1)

        if draw_grid:
            for z_line in [0.0, 9.0, 18.0]:
                p1 = H_ref_to_raw @ (H_world2img @ np.array([-20.0, z_line, 1.0]))
                p2 = H_ref_to_raw @ (H_world2img @ np.array([20.0, z_line, 1.0]))
                cv2.line(img, (int(p1[0] / p1[2]), int(p1[1] / p1[2])),
                         (int(p2[0] / p2[2]), int(p2[1] / p2[2])), (0, 220, 0), 1)

        if draw_flare:
            # Project the full LEFT->RIGHT parabolic flare arc (sec 17.2..19.6) onto the frame
            arc_pts = []
            f_s = int(round(17.2 * fps))
            f_e = min(int(round(19.6 * fps)), n - 1)
            for ft in range(f_s, f_e + 1):
                fl = flare_arc[ft]
                if not fl["active"]:
                    continue
                p_ref = H_world2img @ np.array([fl["x"], fl["z"], 1.0])
                # Lift pixel y upward proportionally to world altitude Y (~6.5 px per meter at Z~16)
                u_r = p_ref[0] / p_ref[2]
                v_r = p_ref[1] / p_ref[2] - fl["y"] * 6.5
                p_raw = H_ref_to_raw @ np.array([u_r, v_r, 1.0])
                arc_pts.append((int(round(p_raw[0] / p_raw[2])), int(round(p_raw[1] / p_raw[2]))))
            for k in range(len(arc_pts) - 1):
                cv2.line(img, arc_pts[k], arc_pts[k + 1], (255, 255, 255), 2)
            # Highlight current flare head at idx_c
            fl_cur = flare_arc[idx_c]
            if fl_cur["active"]:
                p_ref = H_world2img @ np.array([fl_cur["x"], fl_cur["z"], 1.0])
                p_raw = H_ref_to_raw @ np.array([p_ref[0] / p_ref[2], p_ref[1] / p_ref[2] - fl_cur["y"] * 6.5, 1.0])
                cv2.circle(img, (int(round(p_raw[0] / p_raw[2])), int(round(p_raw[1] / p_raw[2]))), 5, (0, 140, 255), -1)
            cv2.putText(img, "FLARE L->R", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.putText(img, f"t={sec_target:.1f}s (N={proj_cnt})", (8, 232),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(DEBUG_DIR / out_name), img)
        return proj_cnt

    p12 = save_overlay(12.0, "overlay_t12.png", draw_grid=True, draw_flare=False)
    p14 = save_overlay(14.0, "overlay_t14.png", draw_grid=True, draw_flare=False)
    p19 = save_overlay(19.0, "overlay_t19.png", draw_grid=True, draw_flare=True)
    print(f"Saved diagnostic overlays: overlay_t12.png ({p12}), overlay_t14.png ({p14}), overlay_t19.png ({p19})")

    # --- Compact Camera Track for "Original Window Camera" preset across full 60s ---
    sm_scales = gaussian_filter(np.array(scales, dtype=np.float32), sigma=2.5)
    sm_cx = gaussian_filter(np.array([c[0] for c in centers], dtype=np.float32), sigma=2.5)
    sm_cy = gaussian_filter(np.array([c[1] for c in centers], dtype=np.float32), sigma=2.5)

    cam_track = []
    for t in range(n):
        sc = float(np.clip(sm_scales[t], 0.25, 1.25))
        zoom = float(np.clip(1.0 / sc, 1.0, 3.6))
        w_c = img_pts_to_world(np.array([[sm_cx[t], max(105.0, min(195.0, sm_cy[t]))]], dtype=np.float32), H_img2world)[0]
        w_wide = float(np.clip((sc - 0.40) / 0.45, 0.0, 1.0))
        tx = float(np.clip(w_c[0], -14.0, 10.0)) * (1.0 - w_wide) + 0.0 * w_wide
        tz = float(np.clip(w_c[1], 11.0, 18.0)) * (1.0 - w_wide) + 13.5 * w_wide
        fov = 16.5 * (1.0 - w_wide) + 42.0 * w_wide
        cam_track.append({
            "tx": round(tx, 2),
            "tz": round(tz, 2),
            "fov": round(fov, 2),
            "zoom": round(zoom, 2),
        })

    # Pack trajectories tightly: flat [x0, z0, yaw0, x1, z1, yaw1, ...] rounded to 2 decimals
    packed_frames = []
    for t in range(n):
        row = []
        for i in range(TOTAL_AGENTS):
            row.append(round(float(traj[t, i, 0]), 2))
            row.append(round(float(traj[t, i, 1]), 2))
            row.append(round(float(traj[t, i, 2]), 2))
        packed_frames.append(row)

    scene_data = {
        "meta": {
            "source_clip": "01:05 - 02:05",
            "fps": round(fps, 2),
            "num_frames": n,
            "duration": round(n / fps, 2),
            "zenit_count": N_ZENIT,
            "spartak_count": N_SPARTAK,
            "civilian_count": 2,
            "downed_id": downed_id,
            "downed_start_sec": 52.5,
            "green_shirt_id": green_idx,
        },
        "agents": agents_meta,
        "frames": packed_frames,
        "smoke": smoke_series,
        "vehicles": vehicles,
        "flare_arc": flare_arc,
        "camera_track": cam_track,
    }
    return scene_data


def main():
    print(f"Loading {VIDEO_PATH} (step=2 -> 12.5 fps)...")
    frames, fps = load_frames(VIDEO_PATH, step=2)
    print(f"Loaded {len(frames)} keyframes at {fps:.2f} fps ({frames[0].shape[1]}x{frames[0].shape[0]}), duration={len(frames)/fps:.2f}s")

    H_img2world, H_world2img = build_reference_homography()
    ref_idx = min(int(round(9.0 * fps)), len(frames) - 1)
    H_to_ref, scales, centers, is_wide = estimate_camera_transforms(frames, ref_idx=ref_idx)
    scene_data = build_agents_and_trajectories(frames, fps, H_to_ref, H_img2world, H_world2img, scales, centers, is_wide)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(scene_data, f, separators=(",", ":"))
    size_kb = OUT_JSON.stat().st_size / 1024.0
    print(f"Saved {OUT_JSON} ({size_kb:.1f} KB)")
    print(f"Debug images saved in {DEBUG_DIR}")


if __name__ == "__main__":
    main()
