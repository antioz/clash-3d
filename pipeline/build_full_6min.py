#!/usr/bin/env python3
"""
Build the complete 6-minute 28-second (00:00 - 06:28, 388.0s, 1940 frames @ 5.0 fps)
3D reconstruction of source.mp4 in ultra-compact binary + JSON format:
  - data/trajectories.bin : flat little-endian Int16Array (1940 * 302 * 3 * 2 = 3,515,280 bytes)
  - data/scene_meta.json  : metadata, 302 agents, vehicles, multi-plume smoke, flare_arc, camera_track
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_BIN = DATA_DIR / "trajectories.bin"
OUT_JSON = DATA_DIR / "scene_meta.json"

FPS = 5.0
DURATION = 388.0
NUM_FRAMES = int(round(DURATION * FPS))  # 1940
N_ZENIT = 140
N_SPARTAK = 160
N_CROWD = N_ZENIT + N_SPARTAK  # 300
N_CIV = 2
TOTAL_AGENTS = N_CROWD + N_CIV  # 302

SCALE_POS = 100.0
SCALE_YAW = 1000.0

DOWNED_ID = 1
DOWNED_START_SEC = 117.5
DOWNED_END_SEC = 145.0
GREEN_SHIRT_ID = 79
PANAMA_ID = 140
BEIGE_GUY_ID = 141
WHITE_STEP_ID = 142
FLARE_WAVER_ID = 143

# Exact Yandex Map "Ледовый мост" geometry:
#   - Parking lot (P): X in [-52, +62], Z in [0, +18.8]
#   - Embankment (наб. РЕКИ ОККЕРВИЛЬ): X in [+60.5, +66.0], Z in [+18, -32]
#   - 14m-wide Okkervil River: X in [+70.0, +84.0] for all Z
#   - Ледовый мост (Pedestrian Bridge): A = (66.0, -24.0) -> B = (88.0, -24.0), width = 5.6m
#   - Far-bank park footpath: B = (88.0, -24.0) -> (104.0, -14.0) -> (116.0, -4.0)
BRIDGE_AX, BRIDGE_AZ = 66.0, -24.0
BRIDGE_BX, BRIDGE_BZ = 88.0, -24.0
BRIDGE_DX = BRIDGE_BX - BRIDGE_AX  # +22.0
BRIDGE_DZ = BRIDGE_BZ - BRIDGE_AZ  #   0.0
BRIDGE_LEN = math.hypot(BRIDGE_DX, BRIDGE_DZ)  # 22.0m
BRIDGE_UX = BRIDGE_DX / BRIDGE_LEN  # +1.0
BRIDGE_UZ = BRIDGE_DZ / BRIDGE_LEN  #  0.0
BRIDGE_NX = -BRIDGE_UZ              #  0.0
BRIDGE_NZ = BRIDGE_UX               # +1.0
BRIDGE_HALF_W = 2.00                # strict deck clamp: Z in [-26.0, -22.0] (inside [-26.1, -21.9])


def world_to_bridge(x, z):
    """Project world (x, z) onto Ледовый мост parametric (t in [0,1], perp in meters)."""
    dx = x - BRIDGE_AX
    dz = z - BRIDGE_AZ
    t = (dx * BRIDGE_UX + dz * BRIDGE_UZ) / BRIDGE_LEN
    perp = dx * BRIDGE_NX + dz * BRIDGE_NZ
    return t, perp


def bridge_to_world(t, perp):
    """Convert Ледовый мост (t, perp) back to world (x, z)."""
    x = BRIDGE_AX + (t * BRIDGE_LEN) * BRIDGE_UX + perp * BRIDGE_NX
    z = BRIDGE_AZ + (t * BRIDGE_LEN) * BRIDGE_UZ + perp * BRIDGE_NZ
    return x, z


def footpath_point(s):
    """
    Far-bank park footpath from bridge exit B = (88.0, -24.0)
    through (104.0, -14.0) to (116.0, -4.0) for s in [0, 1].
    """
    s_c = np.clip(s, 0.0, 1.0)
    s_mid = 0.55
    x = np.where(
        s_c <= s_mid,
        88.0 + (104.0 - 88.0) * (s_c / s_mid),
        104.0 + (116.0 - 104.0) * ((s_c - s_mid) / (1.0 - s_mid)),
    )
    z = np.where(
        s_c <= s_mid,
        -24.0 + (-14.0 - (-24.0)) * (s_c / s_mid),
        -14.0 + (-4.0 - (-14.0)) * ((s_c - s_mid) / (1.0 - s_mid)),
    )
    return x, z


def interp_knots(sec: float, knots) -> float:
    """Piecewise linear interpolation over (t, val) knots."""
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


def interp_knots_vec(sec_arr: np.ndarray, knots) -> np.ndarray:
    """Vectorized piecewise linear interpolation over (t, val) knots."""
    ts = np.array([k[0] for k in knots], dtype=np.float32)
    vs = np.array([k[1] for k in knots], dtype=np.float32)
    return np.interp(sec_arr, ts, vs).astype(np.float32)


def smoothstep_vec(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def bell(sec: float, t0: float, t1: float, t2: float, t3: float, peak: float = 1.0) -> float:
    """Smooth ramp up [t0..t1], hold [t1..t2], ramp down [t2..t3]."""
    if sec <= t0 or sec >= t3:
        return 0.0
    if sec < t1:
        return peak * smoothstep(t0, t1, sec)
    if sec <= t2:
        return peak
    return peak * (1.0 - smoothstep(t2, t3, sec))


def clamp_to_walkable(pos: np.ndarray) -> np.ndarray:
    """
    Strictly enforce exact Yandex Map walkable ground, Okkervil River & Ледовый мост geometry!
    - Parking lot (P): X in [-54.0, +62.0], Z in [0.0, +19.5] (X < 34 stays Z >= 3.5; corner 34..56 stays Z >= -5.0)
    - Embankment (наб. РЕКИ ОККЕРВИЛЬ): X in [+56.0, +66.0], Z in [-32.0, +19.5]
    - 14m-wide Okkervil River: X in [+70.0, +84.0] for all Z.
      ZERO agents may EVER be in 66.5 < X < 87.5 unless strictly on Ледовый мост (Z in [-26.2, -21.8])!
    - Ледовый мост span: A = (66.0, -24.0) -> B = (88.0, -24.0), width 5.6m.
      Keep all bridge agents strictly Z in [-26.05, -21.95] (inside [-26.1, -21.9]) whenever 66.0 < X < 88.0.
    - Far-bank park footpath: X >= 88.0, Z in [-30.0, +10.0].
    """
    x = pos[:, 0]
    z = pos[:, 1]

    # Global bounds
    np.clip(x, -54.0, 122.0, out=x)
    np.clip(z, -32.0, 19.5, out=z)

    # West bank ground footprint:
    # - Far-west parking lot (X < -15.0): Z in [3.5, 19.5]
    m_west_lot = x < -15.0
    if np.any(m_west_lot):
        z[m_west_lot] = np.clip(z[m_west_lot], 3.5, 19.5)

    # - Main parking lot + sidewalk/plaza in front of Ледовый дворец (-15.0 <= X < 56.0): Z in [-13.5, 19.5]
    m_plaza = (x >= -15.0) & (x < 56.0)
    if np.any(m_plaza):
        z[m_plaza] = np.clip(z[m_plaza], -13.5, 19.5)

    # River / Bridge span: 66.0 < X < 88.0
    m_span = (x > 66.0) & (x < 88.0)
    if np.any(m_span):
        xs = x[m_span]
        zs = z[m_span]

        # Off-bridge agents in the river corridor -> push back to nearest bank (X=66.0 or X=88.0)
        # so nobody ever teleports sideways from embankment onto bridge deck!
        m_west_bank = (xs < 77.0) & ((zs < -26.25) | (zs > -21.75))
        m_east_bank = (xs >= 77.0) & ((zs < -26.25) | (zs > -21.75))
        # Bridge deck agents -> strictly clamp Z in [-26.0, -22.0] (inside [-26.1, -21.9])
        m_deck = ~(m_west_bank | m_east_bank)

        rx = xs.copy()
        rz = zs.copy()

        if np.any(m_west_bank):
            rx[m_west_bank] = 66.0
        if np.any(m_east_bank):
            rx[m_east_bank] = 88.0
        if np.any(m_deck):
            rz[m_deck] = np.clip(rz[m_deck], BRIDGE_AZ - BRIDGE_HALF_W, BRIDGE_AZ + BRIDGE_HALF_W)

        x[m_span] = rx
        z[m_span] = rz

    # Far bank park footpath (X >= 88.0)
    m_east = x >= 88.0
    if np.any(m_east):
        x[m_east] = np.clip(x[m_east], 88.0, 122.0)
        z[m_east] = np.clip(z[m_east], -30.0, 10.0)

    # Final safety re-check: ensure Int16 quantization (0.01m) can NEVER put any agent in
    # 66.5 < X < 87.5 outside Z in [-26.1, -21.9]
    m_fix = (x > 66.5) & (x < 87.5) & ((z < -26.05) | (z > -21.95))
    if np.any(m_fix):
        xf = x[m_fix]
        zf = z[m_fix]
        w_side = xf < 67.5
        e_side = xf > 86.5
        mid = ~(w_side | e_side)
        xf = np.where(w_side, 66.0, np.where(e_side, 88.0, xf))
        zf = np.where(mid, np.clip(zf, BRIDGE_AZ - BRIDGE_HALF_W, BRIDGE_AZ + BRIDGE_HALF_W), zf)
        x[m_fix] = xf
        z[m_fix] = zf

    pos[:, 0] = x
    pos[:, 1] = z
    return pos


def apply_repulsion(pos: np.ndarray, min_dist: float = 0.50, iters: int = 3, strength: float = 0.44) -> np.ndarray:
    """Pairwise soft repulsion so crowd agents never overlap or collapse."""
    for _ in range(iters):
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
        mask = (dist > 1e-4) & (dist < min_dist)
        if not mask.any():
            break
        inv_d = np.where(mask, (min_dist - dist) / np.maximum(dist, 1e-4), 0.0)
        push = (diff * inv_d[:, :, None]).sum(axis=1) * strength
        # Cap per-step push so tight bridge bottlenecks stay stable
        np.clip(push, -0.35, 0.35, out=push)
        pos += push
        clamp_to_walkable(pos)
    return pos


def build_vehicles(n: int, fps: float):
    """
    Exact real-video vehicle timeline (offset +65.0s from 01:05 clip):
      - dark_hatch : sec 65.0..68.5 (X = -4 -> -26, Z = 27.0)
      - red_sedan  : sec 71.5..75.0 (X = -26 -> +16, Z = 26.2)
      - silver_car : parked at X = -20.5, Z = 8.5, yaw = 0.35 (sec 0..388)
      - tour_bus   : sec 75.5..87.0 (X = +28 -> -34, Z = 27.4)
      - tour_bus_2 : arrives sec 84.5..87.5 (X = +26 -> +4.5, Z = 27.4),
                     parked 87.5..240.0, drives away left 240.0..255.0
    """
    bus1_knots = [
        (75.5, 28.0),
        (76.0, 24.0),
        (77.0, 18.0),
        (78.0, 12.0),
        (79.0, 6.0),
        (80.0, 1.0),
        (81.0, -3.5),
        (82.0, -7.5),
        (83.0, -11.5),
        (84.0, -16.5),
        (85.0, -22.0),
        (87.0, -34.0),
    ]

    pi_r = round(math.pi, 2)
    vehicles = []
    for t in range(n):
        sec = t / fps
        v_frame = []

        # 1. dark_hatch: sec 65.0..68.5
        if 65.0 <= sec <= 68.5:
            hx = -4.0 + (-26.0 - (-4.0)) * ((sec - 65.0) / 3.5)
            h_vis = True
        else:
            hx = -4.0 if sec < 65.0 else -28.0
            h_vis = False
        v_frame.append({
            "id": "dark_hatch",
            "x": round(hx, 2),
            "z": 27.0,
            "yaw": pi_r,
            "visible": h_vis,
        })

        # 2. red_sedan: sec 71.5..75.0
        if 71.5 <= sec <= 75.0:
            rx = -26.0 + (16.0 - (-26.0)) * ((sec - 71.5) / 3.5)
            r_vis = True
        else:
            rx = -28.0 if sec < 71.5 else 20.0
            r_vis = False
        v_frame.append({
            "id": "red_sedan",
            "x": round(rx, 2),
            "z": 26.2,
            "yaw": 0.0,
            "visible": r_vis,
        })

        # 3. silver_car: parked whole video
        v_frame.append({
            "id": "silver_car",
            "x": -20.5,
            "z": 8.5,
            "yaw": 0.35,
            "visible": True,
        })

        # 4. tour_bus (Bus #1): sec 75.5..87.0
        if 75.5 <= sec <= 87.0:
            b1x = interp_knots(sec, bus1_knots)
            b1_vis = True
        else:
            b1x = 30.0 if sec < 75.5 else -36.0
            b1_vis = False
        v_frame.append({
            "id": "tour_bus",
            "x": round(b1x, 2),
            "z": 27.4,
            "yaw": pi_r,
            "visible": b1_vis,
        })

        # 5. tour_bus_2 (Bus #2): arrives 84.5..87.5, parked 87.5..240.0, departs left 240.0..255.0
        if sec < 84.5:
            b2x = 30.0
            b2_vis = False
        elif sec < 87.5:
            u = (sec - 84.5) / 3.0
            ease = 1.0 - (1.0 - u) ** 2.2
            b2x = 26.0 + (4.5 - 26.0) * ease
            b2_vis = True
        elif sec <= 240.0:
            b2x = 4.5
            b2_vis = True
        elif sec <= 255.0:
            u = (sec - 240.0) / 15.0
            ease = u * u * (3.0 - 2.0 * u)
            b2x = 4.5 + (-36.0 - 4.5) * ease
            b2_vis = True
        else:
            b2x = -38.0
            b2_vis = False
        v_frame.append({
            "id": "tour_bus_2",
            "x": round(b2x, 2),
            "z": 27.4,
            "yaw": pi_r,
            "visible": b2_vis,
        })

        vehicles.append(v_frame)
    return vehicles


def build_smoke_series(n: int, fps: float):
    """
    Multi-plume smoke across all 6:28:
      - 01:12-01:40 (sec 72..100): right crowd smoke (x=14.5, z=16.5)
      - 01:21-01:30 (sec 81..90) : left flank smoke (left_x=-16.5, left_z=16.0)
      - 01:23-02:20 (sec 83..140): colossal center brawl smoke (center_x=-1.5 -> +5.0, center_z=15.0)
      - 02:20-02:40 (sec 140..160): drifting smoke in Zone 3 (x=28, z=16)
      - 03:05-03:25 (sec 185..205): fresh white smoke plume in Zone 3 (center_x=38, center_z=14)
      - 04:25-05:15 (sec 265..315): light haze/smoke near Okkervil bridgehead (x=63, z=22, intensity=0.45)
    """
    smoke = []
    for t in range(n):
        sec = t / fps

        # Right / auxiliary plume (reused cleanly across non-overlapping time windows)
        if sec < 125.0:
            rx, rz = 14.5, 16.5
            r_int = bell(sec, 72.0, 77.0, 90.0, 100.0, peak=0.98)
            if 77.0 <= sec <= 90.0:
                r_int = min(1.0, r_int + 0.02 * math.sin(sec * 0.9))
        elif sec < 210.0:
            rx, rz = 28.0, 16.0
            r_int = bell(sec, 138.0, 144.0, 154.0, 162.0, peak=0.72)
        else:
            rx, rz = 67.0, -24.0
            r_int = bell(sec, 265.0, 275.0, 305.0, 315.0, peak=0.45)

        # Left flank plume (01:21 - 01:30, tapering smoothly)
        lx, lz = -16.5, 16.0
        l_int = bell(sec, 81.0, 82.8, 88.5, 94.0, peak=0.85)

        # Center plume: colossal brawl column (83..140, full 1.0 across 85..125) + Zone 3 fresh plume (185..205)
        if sec < 165.0:
            u_c = max(0.0, min(1.0, (sec - 83.0) / 57.0))
            cx = -1.5 + 6.5 * u_c  # -1.5 -> +5.0
            cz = 15.0
            c_int = bell(sec, 82.5, 85.0, 128.0, 140.0, peak=1.0)
        else:
            cx = 38.0
            cz = 14.0
            c_int = bell(sec, 185.0, 190.0, 199.0, 205.0, peak=0.92)

        smoke.append({
            "x": round(rx, 2),
            "z": round(rz, 2),
            "intensity": round(float(np.clip(r_int, 0.0, 1.0)), 3),
            "center_x": round(cx, 2),
            "center_z": round(cz, 2),
            "center_intensity": round(float(np.clip(c_int, 0.0, 1.0)), 3),
            "left_x": round(lx, 2),
            "left_z": round(lz, 2),
            "left_intensity": round(float(np.clip(l_int, 0.0, 1.0)), 3),
        })
    return smoke


def build_flare_arc(n: int, fps: float):
    """
    ALL 3 REAL FLYING FLARES in flare_arc ({active, x, y, z, trail_alpha}):
      - Flare 1 (sec 60.5..62.5, trail 62.5..65.0):
          (-24.0, 1.6, 13.5) -> peak Y=3.2m -> (-18.0, 0.3, 7.5)
      - Flare 2 (sec 76.2..78.2, trail 78.2..80.2):
          (+12.0, 1.8, 15.5) -> peak Y=8.5m -> (-4.0, 0.5, 14.5)
      - Flare 3 (sec 82.2..84.6, trail 84.6..87.5):
          (-19.0, 1.5, 16.5) -> peak (-2.0, 11.8, 16.5) at sec=83.35 -> (+13.0, 1.2, 15.8)
    """
    # Precompute parabolic parameters for Flare 3 (exact peak at sec=83.35)
    f3_t0, f3_t1, f3_tend = 82.2, 84.6, 87.5
    u3_peak = (83.35 - f3_t0) / (f3_t1 - f3_t0)  # 0.479167
    f3_x_bulge = (-2.0 - (-19.0 + 32.0 * u3_peak)) / (u3_peak * (1.0 - u3_peak))
    f3_y_amp = (11.8 - (1.5 + (1.2 - 1.5) * u3_peak)) / (u3_peak * (1.0 - u3_peak))
    f3_z_bulge = (16.5 - (16.5 + (15.8 - 16.5) * u3_peak)) / (u3_peak * (1.0 - u3_peak))

    # Flare 1: peak Y=3.2m at u=0.5 (linear Y at u=0.5 is 0.95 -> amp = (3.2 - 0.95) / 0.25 = 9.0)
    f1_y_amp = (3.2 - 0.5 * (1.6 + 0.3)) / 0.25
    # Flare 2: peak Y=8.5m at u=0.5 (linear Y at u=0.5 is 1.15 -> amp = (8.5 - 1.15) / 0.25 = 29.4)
    f2_y_amp = (8.5 - 0.5 * (1.8 + 0.5)) / 0.25

    flare_arc = []
    for t in range(n):
        sec = t / fps

        # Flare 1: 60.5..62.5 (trail fades 62.5..65.0)
        if 60.5 <= sec <= 62.5:
            u = (sec - 60.5) / 2.0
            fx = -24.0 + (-18.0 - (-24.0)) * u
            fy = 1.6 + (0.3 - 1.6) * u + f1_y_amp * u * (1.0 - u)
            fz = 13.5 + (7.5 - 13.5) * u
            trail_alpha = min(1.0, (sec - 60.5) / 0.20)
            flare_arc.append({
                "active": True,
                "x": round(fx, 2),
                "y": round(fy, 2),
                "z": round(fz, 2),
                "trail_alpha": round(trail_alpha, 3),
            })
        elif 62.5 < sec <= 65.0:
            trail_alpha = max(0.0, 1.0 - (sec - 62.5) / 2.5)
            flare_arc.append({
                "active": False,
                "x": -18.0,
                "y": 0.3,
                "z": 7.5,
                "trail_alpha": round(trail_alpha, 3),
            })

        # Flare 2: 76.2..78.2 (trail fades 78.2..80.2)
        elif 76.2 <= sec <= 78.2:
            u = (sec - 76.2) / 2.0
            fx = 12.0 + (-4.0 - 12.0) * u
            fy = 1.8 + (0.5 - 1.8) * u + f2_y_amp * u * (1.0 - u)
            fz = 15.5 + (14.5 - 15.5) * u
            trail_alpha = min(1.0, (sec - 76.2) / 0.20)
            flare_arc.append({
                "active": True,
                "x": round(fx, 2),
                "y": round(fy, 2),
                "z": round(fz, 2),
                "trail_alpha": round(trail_alpha, 3),
            })
        elif 78.2 < sec <= 80.2:
            trail_alpha = max(0.0, 1.0 - (sec - 78.2) / 2.0)
            flare_arc.append({
                "active": False,
                "x": -4.0,
                "y": 0.5,
                "z": 14.5,
                "trail_alpha": round(trail_alpha, 3),
            })

        # Flare 3: 82.2..84.6 (trail fades 84.6..87.5)
        elif f3_t0 <= sec <= f3_t1:
            u = (sec - f3_t0) / (f3_t1 - f3_t0)
            fx = -19.0 + 32.0 * u + f3_x_bulge * u * (1.0 - u)
            fy = 1.5 + (1.2 - 1.5) * u + f3_y_amp * u * (1.0 - u)
            fz = 16.5 + (15.8 - 16.5) * u + f3_z_bulge * u * (1.0 - u)
            trail_alpha = min(1.0, (sec - f3_t0) / 0.25)
            flare_arc.append({
                "active": True,
                "x": round(fx, 2),
                "y": round(fy, 2),
                "z": round(fz, 2),
                "trail_alpha": round(trail_alpha, 3),
            })
        elif f3_t1 < sec <= f3_tend:
            trail_alpha = max(0.0, 1.0 - (sec - f3_t1) / (f3_tend - f3_t1))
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


def build_camera_track(n: int, fps: float):
    """
    Smooth cameraman track { px, py, pz, tx, tz, fov } across all 4 zones:
      - 00:00 - 01:05 (sec 0..65)   : Zone 1 gathering & approach (balcony panning left/right)
      - 01:05 - 02:20 (sec 65..140) : Zone 2 main clash (classic balcony view + slight zooms)
      - 02:20 - 03:55 (sec 140..235): Zone 3 parking breakthrough & 2nd wave skirmishes
      - 04:00 - 06:28 (sec 240..388): Okkervil Bridge charge, 85s battle & park retreat
    Note: pz and tz use the same data-space Z convention (+Z = north toward building/bridge,
    -Z = south toward balcony, so Three.js uses -pz and -tz).
    """
    px_knots = [
        (0.0, -8.0), (28.0, -10.0), (38.0, 4.0), (50.0, -4.0), (65.0, 0.0),
        (132.0, 0.0), (150.0, 16.0), (170.0, 24.0), (195.0, 34.0), (225.0, 44.0),
        (240.0, 50.0), (255.0, 50.0), (310.0, 50.0), (345.0, 50.0), (370.0, 50.0), (388.0, 50.0),
    ]
    py_knots = [
        (0.0, 14.5), (65.0, 14.8), (132.0, 14.8), (155.0, 15.8), (225.0, 17.2),
        (240.0, 18.0), (345.0, 18.0), (388.0, 18.0),
    ]
    pz_knots = [
        (0.0, -19.8), (65.0, -19.8), (132.0, -19.8), (160.0, -6.0), (195.0, 14.0), (225.0, 34.0),
        (240.0, 44.0), (255.0, 44.0), (345.0, 44.0), (388.0, 44.0),
    ]
    tx_knots = [
        (0.0, -39.0), (24.0, -37.0), (32.0, -34.0), (40.0, 22.0), (48.0, 16.0),
        (56.0, -24.0), (65.0, -14.0), (70.0, -8.0), (76.0, -1.0), (80.0, -1.0),
        (95.0, 0.0), (110.0, 1.0), (125.0, 4.0), (145.0, 28.0), (170.0, 46.0),
        (195.0, 58.0), (220.0, 66.0), (240.0, 76.0), (255.0, 76.0), (310.0, 76.0),
        (345.0, 76.0), (370.0, 76.0), (388.0, 76.0),
    ]
    tz_knots = [
        (0.0, 15.2), (65.0, 14.8), (78.0, 14.6), (118.0, 13.0), (145.0, 9.5),
        (170.0, 2.0), (195.0, -8.0), (225.0, -18.5), (240.0, -24.0), (255.0, -24.0), (310.0, -24.0),
        (345.0, -24.0), (370.0, -24.0), (388.0, -24.0),
    ]
    fov_knots = [
        (0.0, 36.0), (28.0, 32.0), (40.0, 38.0), (58.0, 40.0), (66.0, 32.0),
        (72.0, 40.0), (78.0, 42.0), (88.0, 34.0), (110.0, 38.0), (125.0, 42.0),
        (155.0, 46.0), (195.0, 44.0), (230.0, 42.0), (245.0, 40.0), (310.0, 40.0),
        (355.0, 42.0), (388.0, 44.0),
    ]

    px = np.array([interp_knots(t / fps, px_knots) for t in range(n)], dtype=np.float32)
    py = np.array([interp_knots(t / fps, py_knots) for t in range(n)], dtype=np.float32)
    pz = np.array([interp_knots(t / fps, pz_knots) for t in range(n)], dtype=np.float32)
    tx = np.array([interp_knots(t / fps, tx_knots) for t in range(n)], dtype=np.float32)
    tz = np.array([interp_knots(t / fps, tz_knots) for t in range(n)], dtype=np.float32)
    fov = np.array([interp_knots(t / fps, fov_knots) for t in range(n)], dtype=np.float32)

    # Smooth camera motion so pans feel cinematic and organic
    sigma = 4.0
    px = gaussian_filter(px, sigma=sigma)
    py = gaussian_filter(py, sigma=sigma)
    pz = gaussian_filter(pz, sigma=sigma)
    tx = gaussian_filter(tx, sigma=sigma)
    tz = gaussian_filter(tz, sigma=sigma)
    fov = gaussian_filter(fov, sigma=sigma)

    cam_track = []
    for t in range(n):
        cam_track.append({
            "px": round(float(px[t]), 2),
            "py": round(float(py[t]), 2),
            "pz": round(float(pz[t]), 2),
            "tx": round(float(tx[t]), 2),
            "tz": round(float(tz[t]), 2),
            "fov": round(float(fov[t]), 1),
        })
    return cam_track


def build_simulation():
    rng = np.random.default_rng(20050628)

    # --- Stratified organic formation coordinates (u, v) in [0, 1]^2 ---
    # Zenit: u=1 is front (rightmost), u=0 is rear (leftmost)
    # Spartak: u=1 is front (leftmost), u=0 is rear (rightmost)
    def generate_formation_uv(count, n_cols, n_rows):
        us, vs = [], []
        for idx in range(count):
            col = idx % n_cols
            row = (idx // n_cols) % n_rows
            u = (col + 0.5 + rng.uniform(-0.36, 0.36)) / n_cols
            v = (row + 0.5 + rng.uniform(-0.36, 0.36)) / n_rows
            us.append(np.clip(u, 0.02, 0.98))
            vs.append(np.clip(v, 0.03, 0.97))
        uv = np.stack([np.array(us, dtype=np.float32), np.array(vs, dtype=np.float32)], axis=1)
        order = np.argsort(-uv[:, 0])
        return uv[order]

    zen_uv = generate_formation_uv(N_ZENIT, n_cols=20, n_rows=7)
    red_uv = generate_formation_uv(N_SPARTAK, n_cols=20, n_rows=8)

    # Ensure GREEN_SHIRT_ID (79) is cleanly positioned in Zenit mid-back
    zen_uv[GREEN_SHIRT_ID, 0] = 0.45
    zen_uv[GREEN_SHIRT_ID, 1] = 0.58
    # Ensure DOWNED_ID (1) is near front-bottom of Zenit
    zen_uv[DOWNED_ID, 0] = 0.94
    zen_uv[DOWNED_ID, 1] = 0.14

    # Individual recognizable Spartak front-row characters:
    # 140 (idx 0): 2.02m Giant in White Panama — right in the very front row of Spartak!
    red_uv[PANAMA_ID - N_ZENIT, 0] = 0.985
    red_uv[PANAMA_ID - N_ZENIT, 1] = 0.46
    # 141 (idx 1): Guy in Beige standing slightly aside at 00:40-00:52
    red_uv[BEIGE_GUY_ID - N_ZENIT, 0] = 0.94
    red_uv[BEIGE_GUY_ID - N_ZENIT, 1] = 0.15
    # 142 (idx 2): Guy in White stepping out ahead of red wall at 00:47-00:54
    red_uv[WHITE_STEP_ID - N_ZENIT, 0] = 0.96
    red_uv[WHITE_STEP_ID - N_ZENIT, 1] = 0.52
    # 143 (idx 3): Foreground Spartak fighter waving handheld flare at 01:26-01:36
    red_uv[FLARE_WAVER_ID - N_ZENIT, 0] = 0.92
    red_uv[FLARE_WAVER_ID - N_ZENIT, 1] = 0.12

    ag_freq_x = rng.uniform(0.32, 0.92, size=N_CROWD).astype(np.float32)
    ag_freq_z = rng.uniform(0.28, 0.84, size=N_CROWD).astype(np.float32)
    ag_phase_x = rng.uniform(0.0, 2.0 * math.pi, size=N_CROWD).astype(np.float32)
    ag_phase_z = rng.uniform(0.0, 2.0 * math.pi, size=N_CROWD).astype(np.float32)
    ag_surge_bias = rng.uniform(-1.0, 1.0, size=N_CROWD).astype(np.float32)

    # Precomputed organic scatter offsets & staggered individual break-off delays (0..18s)
    # for the 4 tactical groups in Phase 4 (sec = 115..255):
    #   Z_chase   : 0..94   (95 black)
    #   Z_rem     : 95..139 (45 black)
    #   R_core    : 140..234 (95 red)
    #   R_retreat : 235..299 (65 red)
    split_u = rng.uniform(0.0, 1.0, size=N_CROWD).astype(np.float32)
    split_v = rng.uniform(0.0, 1.0, size=N_CROWD).astype(np.float32)
    split_jx = rng.normal(0.0, 1.0, size=N_CROWD).astype(np.float32)
    split_jz = rng.normal(0.0, 1.0, size=N_CROWD).astype(np.float32)
    np.clip(split_jx, -1.8, 1.8, out=split_jx)
    np.clip(split_jz, -1.8, 1.8, out=split_jz)

    # Staggered individual break-off delays so the crowd organically SCATTERS ("рассыпается")
    # over sec = 115..145 instead of jerking in unison!
    break_delay = np.zeros(N_CROWD, dtype=np.float32)
    # R_retreat (65 red): individual break-off delay 0..18s (outer/rear reds peel off earliest!)
    r_ret_rank = np.linspace(0.0, 1.0, 65, dtype=np.float32)
    rng.shuffle(r_ret_rank)
    break_delay[235:300] = np.clip(18.0 * r_ret_rank + rng.uniform(-1.2, 1.2, size=65), 0.0, 18.0)
    # Z_chase (95 black): individual chase delay 1.5..19.5s (chasing in scattered pockets)
    z_ch_rank = np.linspace(0.0, 1.0, 95, dtype=np.float32)
    rng.shuffle(z_ch_rank)
    break_delay[0:95] = np.clip(1.5 + 18.0 * z_ch_rank + rng.uniform(-1.2, 1.2, size=95), 0.5, 19.5)
    # Z_rem (45 black) & R_core (95 red): mild stagger 0..9s when transitioning out of center-left
    break_delay[95:140] = rng.uniform(0.0, 9.0, size=45).astype(np.float32)
    break_delay[140:235] = rng.uniform(0.0, 9.0, size=95).astype(np.float32)

    # 6 organic scattered micro-clusters for R_retreat & Z_chase so they fan out in loose groups
    cluster_dx_table = np.array([-5.5, -2.5, 0.5, 3.2, 5.8, -1.0], dtype=np.float32)
    cluster_dz_table = np.array([-2.8, 1.8, -1.4, 2.2, -3.2, 0.4], dtype=np.float32)
    agent_cluster = rng.integers(0, 6, size=N_CROWD)
    cluster_dx = cluster_dx_table[agent_cluster] + rng.uniform(-1.8, 1.8, size=N_CROWD).astype(np.float32)
    cluster_dz = cluster_dz_table[agent_cluster] + rng.uniform(-1.5, 1.5, size=N_CROWD).astype(np.float32)

    # Normalized u within Front Block (0..84) and Rear Block (85..139) for Event 1 (sec = 50..70)
    zu_front_norm = (zen_uv[:85, 0] - zen_uv[:85, 0].min()) / max(1e-4, float(zen_uv[:85, 0].max() - zen_uv[:85, 0].min()))
    zu_rear_norm = (zen_uv[85:, 0] - zen_uv[85:, 0].min()) / max(1e-4, float(zen_uv[85:, 0].max() - zen_uv[85:, 0].min()))

    # =========================================================================
    # EXACT VERIFIED 6:28 CROWD ENVELOPE KNOTS (sec = 0.0 .. 230.0; bridge phase computed parametrically!)
    # =========================================================================
    # Zenit X bounds (left rear -> right front in Zone 1 & Zone 2)
    # Note: sec 90..115 pushes Zenit front rightward into [-6..+6] to wrap/envelop Spartak visually!
    zen_xmin_knots = [
        (0.0, -48.0), (30.0, -47.0), (55.0, -45.0),
        (65.0, -27.0), (73.0, -23.0), (75.0, -23.0), (77.0, -22.0), (78.0, -21.0),
        (79.0, -19.0), (83.0, -18.5), (86.0, -16.0), (89.0, -15.0), (95.0, -13.5),
        (103.0, -12.5), (112.0, -13.5), (118.0, -16.0), (125.0, -17.0),
        # 02:05-02:35 breakthrough right into Zone 3
        (132.0, -4.0), (142.0, 8.0), (155.0, 14.0),
        (185.0, 22.0), (205.0, 26.0), (225.0, 36.0), (235.0, 48.0),
    ]
    zen_xmax_knots = [
        (0.0, -32.0), (30.0, -31.5), (55.0, -29.0),
        (65.0, -13.0), (73.0, -9.5), (75.0, -8.0), (77.0, -3.5), (77.6, -2.0), (78.0, -1.0),
        (79.0, 3.8), (83.0, 4.5), (86.0, 4.0), (89.0, 4.2), (95.0, 5.8),
        (103.0, 6.4), (112.0, 5.6), (118.0, 2.2), (125.0, 0.5),
        # 02:05-02:35 breakthrough right into Zone 3
        (132.0, 18.0), (142.0, 38.0), (155.0, 48.0),
        (185.0, 52.0), (205.0, 54.0), (225.0, 58.0), (235.0, 62.0),
    ]
    zen_zmin_knots = [
        (0.0, 12.5), (65.0, 12.5), (77.0, 12.1), (78.0, 12.0), (79.0, 11.4),
        (95.0, 10.6), (112.0, 10.6), (125.0, 11.5), (138.0, 6.0), (225.0, 11.5), (235.0, 14.0),
    ]
    zen_zmax_knots = [
        (0.0, 18.2), (75.0, 18.2), (78.0, 18.4), (125.0, 18.4),
        (145.0, 18.6), (225.0, 19.0), (235.0, 19.4),
    ]

    # Spartak X bounds (right rear -> left front during Zone 1-2; then chasing right into Zone 3)
    red_xmin_knots = [
        (0.0, 28.0), (30.0, 22.0), (55.0, 14.0),
        (65.0, 9.0), (73.0, 5.5), (75.0, 4.0), (77.0, -0.5), (77.6, -2.0), (78.0, -3.0),
        (79.0, -6.8), (83.0, -7.0), (86.0, -7.2), (89.0, -6.8), (95.0, -5.8),
        (103.0, -5.2), (112.0, -6.5), (118.0, -10.5), (125.0, -13.0),
        # 02:05-02:35 breakthrough right into Zone 3
        (134.0, 2.0), (145.0, 10.0), (155.0, 6.0),
        (185.0, 16.0), (205.0, 20.0), (225.0, 34.0), (235.0, 44.0),
    ]
    red_xmax_knots = [
        (0.0, 48.0), (30.0, 41.0), (55.0, 32.0),
        (65.0, 25.0), (73.0, 22.0), (75.0, 22.0), (77.0, 21.0), (78.0, 19.0),
        (79.0, 16.0), (83.0, 15.5), (86.0, 14.2), (89.0, 13.5), (95.0, 12.8),
        (103.0, 12.5), (112.0, 11.5), (118.0, 9.5), (125.0, 8.0),
        # 02:05-02:35 breakthrough right into Zone 3
        (134.0, 28.0), (145.0, 44.0), (155.0, 46.0),
        (185.0, 50.0), (205.0, 52.0), (225.0, 58.0), (235.0, 64.0),
    ]
    red_zmin_knots = [
        (0.0, 12.0), (78.0, 12.0), (79.0, 11.5), (95.0, 12.6), (112.0, 12.6), (125.0, 11.8),
        (138.0, 6.0), (225.0, 11.5), (235.0, 12.0),
    ]
    red_zmax_knots = [
        (0.0, 18.2), (75.0, 18.2), (78.0, 18.4), (95.0, 17.6), (112.0, 17.6), (125.0, 18.2),
        (145.0, 18.6), (225.0, 19.2), (235.0, 19.4),
    ]

    # --- Special Verified Foreground Individuals (in Zone 2 main clash, offset +65s) ---
    def pick_front_bottom(uv, offset, count, exclude):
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

    used_special = {GREEN_SHIRT_ID, DOWNED_ID, PANAMA_ID, BEIGE_GUY_ID, WHITE_STEP_ID, FLARE_WAVER_ID}
    skirm_85_z = pick_front_bottom(zen_uv, 0, 2, used_special)
    skirm_85_r = pick_front_bottom(red_uv, N_ZENIT, 1, used_special)
    watch_98_z = pick_front_bottom(zen_uv, 0, 2, used_special)
    jog_98_r = pick_front_bottom(red_uv, N_ZENIT, 1, used_special)
    runners_118_z = pick_front_bottom(zen_uv, 0, 3, used_special)
    runners_118_r = pick_front_bottom(red_uv, N_ZENIT, 3, used_special)
    guard_red_id = pick_front_bottom(red_uv, N_ZENIT, 1, used_special)[0]

    # Exact smooth non-teleporting path for Agent 140 (2.02m White Panama) along the outside north edge
    # of Ледовый мост entrance A=(66.0, -24.0) during sec = 308..345:
    #   05:20 (320s): (62.5, -20.5)
    #   05:28 (328s): (65.0, -20.8)
    #   05:37 (337s): (66.5, -21.0)  [exact parapet spot, X <= 66.5 -> 0 river violations]
    #   05:43 (343s): (70.5, -24.0)  [smoothly reconnects on bridge deck via (66.2, -22.2) -> (68.2, -23.2)]
    panama_x_knots = [
        (308.0, 62.0), (314.0, 61.5), (320.0, 62.5), (328.0, 65.0),
        (337.0, 66.5), (339.2, 66.2), (341.0, 68.2), (343.0, 70.5),
    ]
    panama_z_knots = [
        (308.0, -23.0), (314.0, -21.2), (320.0, -20.5), (328.0, -20.8),
        (337.0, -21.0), (339.2, -22.2), (341.0, -23.2), (343.0, -24.0),
    ]

    def compute_targets(sec: float) -> np.ndarray:
        targets = np.zeros((N_CROWD, 2), dtype=np.float32)

        zx0 = interp_knots(sec, zen_xmin_knots)
        zx1 = interp_knots(sec, zen_xmax_knots)
        zz0 = interp_knots(sec, zen_zmin_knots)
        zz1 = interp_knots(sec, zen_zmax_knots)

        rx0 = interp_knots(sec, red_xmin_knots)
        rx1 = interp_knots(sec, red_xmax_knots)
        rz0 = interp_knots(sec, red_zmin_knots)
        rz1 = interp_knots(sec, red_zmax_knots)

        # Intensity weights for organic melee turbulence
        w_melee_z2 = bell(sec, 77.5, 79.0, 125.0, 132.0, peak=1.0)
        w_envelop = bell(sec, 88.0, 93.0, 112.0, 118.0, peak=1.0)
        w_tactical = bell(sec, 114.0, 126.0, 240.0, 252.0, peak=1.0)
        w_bridge_phase = smoothstep(238.0, 255.0, sec)
        w_active = max(w_melee_z2, w_tactical * 0.85, bell(sec, 255.0, 265.0, 342.0, 355.0, peak=0.75))

        # --- Base Zone 1 & Zone 2 Formations (sec 0..130) ---
        zu = zen_uv[:, 0]
        zv = zen_uv[:, 1]
        zu_eff = zu ** (1.0 - 0.14 * w_melee_z2)
        tx_z = zx0 + (zx1 - zx0) * zu_eff
        z_taper_z = 1.0 - 0.16 * ((1.0 - zu) ** 2.4)
        tz_z = 0.5 * (zz0 + zz1) + (zv - 0.5) * (zz1 - zz0) * z_taper_z

        # EVENT 1 (00:50 - 01:10, sec = 50..70): Left Zenit Marches in TWO DISTINCT BLOCKS!
        # Front Block (85 agents, ids 0..84) and Rear Block (55 agents, ids 85..139) separated by >= 5.5m gap,
        # then rear block closes up into the main wall at sec = 72..77 right before collision.
        w_two_blocks = bell(sec, 47.0, 50.0, 70.5, 76.2, peak=1.0)
        if w_two_blocks > 0.001:
            # Front block occupies [zx1 - 9.2, zx1]; gap = 6.3m; Rear block occupies [zx1 - 21.8, zx1 - 15.5]
            tx_front = (zx1 - 9.2) + 9.2 * zu_front_norm
            tx_rear = (zx1 - 21.8) + 6.3 * zu_rear_norm
            tx_split = np.concatenate([tx_front, tx_rear])
            tx_z = (1.0 - w_two_blocks) * tx_z + w_two_blocks * tx_split

        # 01:30-01:55 (sec 90..115): Zenit (dark) wraps/envelops around front & near side of Spartak!
        if w_envelop > 0.001:
            near_flank_z = np.clip((0.52 - zv) / 0.52, 0.0, 1.0) * np.clip((zu - 0.35) / 0.65, 0.0, 1.0)
            far_flank_z = np.clip((zv - 0.58) / 0.42, 0.0, 1.0) * np.clip((zu - 0.45) / 0.55, 0.0, 1.0)
            tx_z += w_envelop * (3.6 * near_flank_z + 2.2 * far_flank_z)
            tz_z -= w_envelop * 1.45 * near_flank_z
            tz_z += w_envelop * 0.65 * far_flank_z

        front_z = np.clip((zu - 0.55) / 0.45, 0.0, 1.0)
        amp_x_z = 0.20 + w_active * (0.35 + 1.35 * front_z)
        amp_z_z = 0.16 + w_active * (0.25 + 0.75 * front_z)

        # Subtle chant bounce at sec ~ 30 in Zone 1
        w_chant = bell(sec, 25.0, 29.0, 33.0, 38.0, peak=1.0)
        tx_z += amp_x_z * np.sin(sec * ag_freq_x[:N_ZENIT] * 2.1 + ag_phase_x[:N_ZENIT]) \
              + w_active * front_z * 0.70 * np.sin(sec * 0.46 + ag_surge_bias[:N_ZENIT] * 3.1) \
              + w_chant * front_z * 0.35 * np.sin(sec * 3.5 + ag_phase_x[:N_ZENIT])
        tz_z += amp_z_z * np.cos(sec * ag_freq_z[:N_ZENIT] * 1.9 + ag_phase_z[:N_ZENIT])

        targets[:N_ZENIT, 0] = tx_z
        targets[:N_ZENIT, 1] = tz_z

        # --- Spartak (N_ZENIT .. N_CROWD-1) ---
        ru = red_uv[:, 0]
        rv = red_uv[:, 1]
        ru_eff = ru ** (1.0 - 0.14 * w_melee_z2)
        tx_r = rx0 + (rx1 - rx0) * (1.0 - ru_eff)
        z_taper_r = 1.0 - 0.16 * ((1.0 - ru) ** 2.4)
        tz_r = 0.5 * (rz0 + rz1) + (rv - 0.5) * (rz1 - rz0) * z_taper_r

        # During 01:30-01:55 envelopment, compress Spartak front core slightly inward so dark surrounds red
        if w_envelop > 0.001:
            core_r = np.clip((ru - 0.45) / 0.55, 0.0, 1.0)
            tz_r = tz_r + w_envelop * core_r * (14.8 - tz_r) * 0.28

        front_r = np.clip((ru - 0.55) / 0.45, 0.0, 1.0)
        amp_x_r = 0.20 + w_active * (0.35 + 1.35 * front_r)
        amp_z_r = 0.16 + w_active * (0.25 + 0.75 * front_r)

        tx_r += amp_x_r * np.sin(sec * ag_freq_x[N_ZENIT:] * 2.1 + ag_phase_x[N_ZENIT:]) \
              + w_active * front_r * 0.70 * np.sin(sec * 0.48 + ag_surge_bias[N_ZENIT:] * 3.1)
        tz_r += amp_z_r * np.cos(sec * ag_freq_z[N_ZENIT:] * 1.9 + ag_phase_z[N_ZENIT:])

        targets[N_ZENIT:N_CROWD, 0] = tx_r
        targets[N_ZENIT:N_CROWD, 1] = tz_r

        # Keep Zone 1-2 melee cleanly in the upper lot before Event 4 tactical split
        if sec < 125.0:
            targets[:, 1] = np.clip(targets[:, 1], 10.2, 18.6)

        # --- EVENT 4 (01:55 - 04:15, sec = 115..255): ORGANIC STAGGERED SCATTER ("РАССЫПАЕТСЯ") & PURSUIT ---
        if sec >= 114.5 and sec <= 253.0:
            tac_x = np.empty(N_CROWD, dtype=np.float32)
            tac_z = np.empty(N_CROWD, dtype=np.float32)

            # Per-agent effective local time with individual break-off delay (0..18s),
            # smoothly fading out across sec=168..212 so all agents converge at the embankment by 215s
            stagger_fade = 1.0 - smoothstep(168.0, 212.0, sec)
            tau = sec - break_delay * stagger_fade

            # Organic scattered micro-cluster dispersion envelope (peaks during 120..185s, fades by 208s)
            w_cluster = bell(sec, 116.0, 132.0, 178.0, 206.0, peak=1.0)

            # 1) Z_chase (95 black, ids 0..94):
            #    Staggered individual break-off (delay 1.5..19.5s) chasing R_retreat SOUTH/SOUTH-EAST
            #    across the plaza in front of Ледовый дворец (Z: +14 -> -2..-11), then curving east
            #    around the corner onto наб. РЕКИ ОККЕРВИЛЬ (X: +58..+65, Z: -18..-10), then onto Ледовый мост!
            s_zc = slice(0, 95)
            tau_zc = tau[s_zc]
            zc_x0 = interp_knots_vec(tau_zc, [(115.0, -7.0), (128.0, 2.0),  (142.0, 10.0), (160.0, 28.0), (180.0, 52.0), (200.0, 58.0), (215.0, 58.5), (235.0, 61.0), (252.0, 67.5)])
            zc_x1 = interp_knots_vec(tau_zc, [(115.0, 4.0),  (128.0, 18.0), (142.0, 32.0), (160.0, 50.0), (180.0, 64.5), (200.0, 65.0), (215.0, 65.0), (235.0, 69.0), (252.0, 85.5)])
            zc_z0 = interp_knots_vec(tau_zc, [(115.0, 11.5), (128.0, 3.0),  (142.0, -10.0), (160.0, -11.5), (180.0, -14.0), (200.0, -17.0), (215.0, -18.0), (235.0, -25.6), (252.0, -25.8)])
            zc_z1 = interp_knots_vec(tau_zc, [(115.0, 16.5), (128.0, 11.5), (142.0, -0.5),  (160.0, -2.0),  (180.0, -5.0),  (200.0, -9.0),  (215.0, -10.0), (235.0, -21.5), (252.0, -22.2)])
            tac_x[s_zc] = zc_x0 + (zc_x1 - zc_x0) * split_u[s_zc] + w_cluster * cluster_dx[s_zc] + 1.4 * np.sin(sec * ag_freq_x[s_zc] * 1.1 + ag_phase_x[s_zc])
            tac_z[s_zc] = zc_z0 + (zc_z1 - zc_z0) * split_v[s_zc] + w_cluster * cluster_dz[s_zc] + 0.8 * np.cos(sec * ag_freq_z[s_zc] * 1.0 + ag_phase_z[s_zc])

            # 2) Z_rem (45 black, ids 95..139):
            #    125..155: beaten by R_core in center-left (X: -6..+16)
            #    155..215: retreats east & south to rejoin Z_chase near embankment (X: +58..+65, Z: -18..-8)
            #    215..255: driven with Z_chase onto Ледовый мост
            s_zr = slice(95, 140)
            tau_zr = tau[s_zr]
            zr_x0 = interp_knots_vec(tau_zr, [(125.0, -14.0), (145.0, -8.0), (160.0, 4.0),  (180.0, 36.0), (200.0, 56.5), (215.0, 58.0), (235.0, 60.5), (252.0, 67.2)])
            zr_x1 = interp_knots_vec(tau_zr, [(125.0, 2.0),   (145.0, 12.0), (160.0, 24.0), (180.0, 54.0), (200.0, 64.5), (215.0, 65.0), (235.0, 68.0), (252.0, 82.0)])
            zr_z0 = interp_knots_vec(tau_zr, [(125.0, 11.5),  (145.0, 10.5), (160.0, 8.5),  (180.0, 4.0),  (200.0, -9.0), (215.0, -18.0), (235.0, -25.6), (252.0, -25.8)])
            zr_z1 = interp_knots_vec(tau_zr, [(125.0, 17.8),  (145.0, 17.5), (160.0, 16.5), (180.0, 13.0), (200.0, 2.0),  (215.0, -8.0),  (235.0, -21.5), (252.0, -22.2)])
            tac_x[s_zr] = zr_x0 + (zr_x1 - zr_x0) * split_u[s_zr] + 1.6 * np.sin(sec * ag_freq_x[s_zr] * 1.2 + ag_phase_x[s_zr])
            tac_z[s_zr] = zr_z0 + (zr_z1 - zr_z0) * split_v[s_zr] + 0.9 * np.cos(sec * ag_freq_z[s_zr] * 1.1 + ag_phase_z[s_zr])

            # 3) R_core (95 strongest red, ids 140..234):
            #    125..155: beats Z_rem in center-left (X: -6..+16, Z: 12..18)
            #    155..215: regroups slowly around the corner (X: +35..+62, Z: +8..-4)
            #    215..255: reunited Spartak advances down наб. РЕКИ ОККЕРВИЛЬ (X: +58..+65, Z: -10..-24)
            s_rc = slice(140, 235)
            tau_rc = tau[s_rc]
            rc_x0 = interp_knots_vec(tau_rc, [(125.0, -7.0), (145.0, -6.0), (160.0, 2.0),  (185.0, 22.0), (215.0, 35.0), (235.0, 58.0), (252.0, 58.5)])
            rc_x1 = interp_knots_vec(tau_rc, [(125.0, 11.0), (145.0, 16.0), (160.0, 22.0), (185.0, 46.0), (215.0, 62.0), (235.0, 65.0), (252.0, 65.5)])
            rc_z0 = interp_knots_vec(tau_rc, [(125.0, 12.0), (145.0, 12.0), (160.0, 10.5), (185.0, 5.0),  (215.0, -4.0), (235.0, -19.0), (252.0, -25.5)])
            rc_z1 = interp_knots_vec(tau_rc, [(125.0, 18.0), (145.0, 18.0), (160.0, 17.5), (185.0, 13.5), (215.0, 8.0),  (235.0, -9.0),  (252.0, -14.0)])
            tac_x[s_rc] = rc_x0 + (rc_x1 - rc_x0) * split_u[s_rc] + 1.3 * np.sin(sec * ag_freq_x[s_rc] * 1.0 + ag_phase_x[s_rc])
            tac_z[s_rc] = rc_z0 + (rc_z1 - rc_z0) * split_v[s_rc] + 0.7 * np.cos(sec * ag_freq_z[s_rc] * 0.95 + ag_phase_z[s_rc])

            # 4) R_retreat (65 red, ids 235..299):
            #    Staggered individual break-off (delay 0..18s) fanning out SOUTH / SOUTH-EAST directly
            #    toward ЛЕДОВЫЙ ДВОРЕЦ (Z: +14 -> -2..-12 onto the sidewalk/plaza in front of Ледовый дворец!),
            #    then curving east around the corner toward наб. РЕКИ ОККЕРВИЛЬ to link up with R_core!
            s_rr = slice(235, 300)
            tau_rr = tau[s_rr]
            rr_x0 = interp_knots_vec(tau_rr, [(115.0, 4.0),  (128.0, 10.0), (142.0, 16.0), (160.0, 34.0), (180.0, 54.0), (200.0, 58.0), (215.0, 58.0), (235.0, 58.0), (252.0, 58.5)])
            rr_x1 = interp_knots_vec(tau_rr, [(115.0, 14.0), (128.0, 24.0), (142.0, 38.0), (160.0, 54.0), (180.0, 64.5), (200.0, 65.0), (215.0, 65.0), (235.0, 65.0), (252.0, 65.5)])
            rr_z0 = interp_knots_vec(tau_rr, [(115.0, 11.5), (128.0, 2.0),  (142.0, -11.5), (160.0, -11.5), (180.0, -10.5), (200.0, -10.0), (215.0, -10.0), (235.0, -20.0), (252.0, -25.5)])
            rr_z1 = interp_knots_vec(tau_rr, [(115.0, 16.5), (128.0, 9.5),  (142.0, -2.0),  (160.0, -2.5),  (180.0, -2.0),  (200.0, -2.0),  (215.0, -1.0),  (235.0, -10.0), (252.0, -15.0)])
            tac_x[s_rr] = rr_x0 + (rr_x1 - rr_x0) * split_u[s_rr] + w_cluster * cluster_dx[s_rr] + 1.5 * np.sin(sec * ag_freq_x[s_rr] * 1.15 + ag_phase_x[s_rr])
            tac_z[s_rr] = rr_z0 + (rr_z1 - rr_z0) * split_v[s_rr] + w_cluster * cluster_dz[s_rr] + 0.8 * np.cos(sec * ag_freq_z[s_rr] * 1.05 + ag_phase_z[s_rr])

            # Keep embankment agents strictly west of the river (X <= 65.5) until bridge entry (sec >= 230)
            if sec < 230.0:
                np.clip(tac_x, -54.0, 65.5, out=tac_x)

            # Per-agent smooth tactical blend weight (gradual 14s ramp-in per agent -> NO unison jerk!)
            w_tac_out = 1.0 - smoothstep(240.0, 252.0, sec)
            w_tac_vec = np.zeros(N_CROWD, dtype=np.float32)
            w_tac_vec[s_zc] = smoothstep_vec(115.0, 129.0, tau_zc) * w_tac_out
            w_tac_vec[s_rr] = smoothstep_vec(115.0, 129.0, tau_rr) * w_tac_out
            w_tac_vec[s_zr] = smoothstep_vec(124.0, 136.0, tau_zr) * w_tac_out
            w_tac_vec[s_rc] = smoothstep_vec(124.0, 136.0, tau_rc) * w_tac_out

            targets[:, 0] = (1.0 - w_tac_vec) * targets[:, 0] + w_tac_vec * tac_x
            targets[:, 1] = (1.0 - w_tac_vec) * targets[:, 1] + w_tac_vec * tac_z

        # --- EVENT 5: BATTLE OF ЛЕДОВЫЙ МОСТ (sec = 240..388, 04:00 - 06:28) ---
        # Bridge centerline: A = (66.0, -24.0) -> B = (88.0, -24.0), len 22.0m, width 5.6m (strictly Z in [-26.0, -22.0])
        if w_bridge_phase > 0.001:
            # --- Zenit on Ледовый мост & Far-Bank Park Footpath ---
            # 240..255: driven onto bridge X in [67, 87], Z in [-26.0, -22.0] (t in [0.06, 0.94])
            # 255..345: 90-second bridgehead battle, Zenit pushed steadily east from [0.06, 0.94] -> [0.46, 0.98]
            # 345..388: Zenit retreats off B=(88, -24) up park footpath (88, -24) -> (104, -14) -> (116, -4)
            z_tmin = interp_knots(sec, [
                (238.0, -0.15), (255.0, 0.06), (285.0, 0.18), (315.0, 0.32), (345.0, 0.46),
                (362.0, 1.05), (376.0, 1.24), (388.0, 1.40),
            ])
            z_tmax = interp_knots(sec, [
                (238.0, 0.35), (255.0, 0.94), (285.0, 0.95), (315.0, 0.96), (345.0, 0.98),
                (362.0, 1.56), (376.0, 1.82), (388.0, 2.00),
            ])
            # zu=1 is front (faces Spartak at lower t), zu=0 is rear (higher t toward B / park)
            z_t = z_tmin + (z_tmax - z_tmin) * (1.0 - zu)
            z_t += 0.018 * np.sin(sec * ag_freq_x[:N_ZENIT] * 1.8 + ag_phase_x[:N_ZENIT])
            z_perp = (zv - 0.5) * 3.70 + 0.10 * np.cos(sec * ag_freq_z[:N_ZENIT] * 1.6 + ag_phase_z[:N_ZENIT])
            np.clip(z_perp, -1.94, 1.94, out=z_perp)

            bx_z, bz_z = bridge_to_world(np.clip(z_t, -0.25, 1.0), z_perp)
            m_fp = z_t > 1.0
            if np.any(m_fp):
                s_fp = np.clip((z_t[m_fp] - 1.0) / 1.0, 0.0, 1.0)
                fpx, fpz = footpath_point(s_fp)
                # Spread gently across footpath width (~3.8m), perpendicular to (+16, +10) = (-0.53, +0.85)
                fp_off = (zv[m_fp] - 0.5) * 3.8
                bx_z[m_fp] = np.maximum(88.2, fpx - fp_off * 0.53)
                bz_z[m_fp] = fpz + fp_off * 0.85

            targets[:N_ZENIT, 0] = (1.0 - w_bridge_phase) * targets[:N_ZENIT, 0] + w_bridge_phase * bx_z
            targets[:N_ZENIT, 1] = (1.0 - w_bridge_phase) * targets[:N_ZENIT, 1] + w_bridge_phase * bz_z

            # --- Spartak on Embankment Apron (240..255), Bridgehead Battle (255..345), Victory Deck (345..388) ---
            r_tmin = interp_knots(sec, [
                (238.0, -0.55), (255.0, -0.38), (285.0, -0.32), (315.0, -0.25), (345.0, -0.18),
                (362.0, 0.05), (376.0, 0.06), (388.0, 0.06),
            ])
            r_tmax = interp_knots(sec, [
                (238.0, -0.02), (255.0, 0.04), (285.0, 0.18), (315.0, 0.32), (345.0, 0.48),
                (362.0, 0.94), (376.0, 0.95), (388.0, 0.95),
            ])
            # ru=1 is front (highest t, pushing onto bridge), ru=0 is rear (lowest t, on embankment apron)
            r_t = r_tmin + (r_tmax - r_tmin) * ru
            r_t += 0.018 * np.sin(sec * ag_freq_x[N_ZENIT:] * 1.8 + ag_phase_x[N_ZENIT:])

            w_victory_deck = smoothstep(346.0, 362.0, sec)
            # Embankment apron right north/west of bridge entrance A=(66, -24): X in [58.5, 65.2], Z in [-25.6, -13.0]
            apron_x = 58.5 + (65.2 - 58.5) * rv
            apron_z = -25.6 + (-13.0 - (-25.6)) * (1.0 - ru)
            # Funnel smoothly into Z in [-25.95, -22.05] when r_t >= -0.02
            r_perp = (rv - 0.5) * 3.70 + 0.10 * np.cos(sec * ag_freq_z[N_ZENIT:] * 1.6 + ag_phase_z[N_ZENIT:])
            np.clip(r_perp, -1.94, 1.94, out=r_perp)
            bx_r, bz_r = bridge_to_world(r_t, r_perp)

            w_apron = np.clip((-0.02 - r_t) / 0.24, 0.0, 1.0) * (1.0 - w_victory_deck)
            bx_r = (1.0 - w_apron) * bx_r + w_apron * apron_x
            bz_r = (1.0 - w_apron) * bz_r + w_apron * apron_z

            targets[N_ZENIT:N_CROWD, 0] = (1.0 - w_bridge_phase) * targets[N_ZENIT:N_CROWD, 0] + w_bridge_phase * bx_r
            targets[N_ZENIT:N_CROWD, 1] = (1.0 - w_bridge_phase) * targets[N_ZENIT:N_CROWD, 1] + w_bridge_phase * bz_r

        # --- CRITICAL: AGENT 140 (2.02m Giant in White Panama) ZERO TELEPORTING (sec = 308..347) ---
        w_panama_parapet = bell(sec, 308.0, 316.0, 343.0, 347.0, peak=1.0)
        if w_panama_parapet > 0.001:
            px_p = interp_knots(sec, panama_x_knots)
            pz_p = interp_knots(sec, panama_z_knots)
            targets[PANAMA_ID, 0] = (1.0 - w_panama_parapet) * targets[PANAMA_ID, 0] + w_panama_parapet * px_p
            targets[PANAMA_ID, 1] = (1.0 - w_panama_parapet) * targets[PANAMA_ID, 1] + w_panama_parapet * pz_p

        # --- EVENT 3 (01:26 - 01:36, sec = 86..96): Foreground Fighter (id=143) Waving Handheld Flare ---
        w_waver = bell(sec, 83.5, 85.2, 96.8, 99.0, peak=1.0)
        if w_waver > 0.001:
            wx_f = 1.5 + 0.22 * math.sin(sec * 1.4)
            wz_f = 9.8 + 0.16 * math.cos(sec * 1.1)
            targets[FLARE_WAVER_ID, 0] = (1.0 - w_waver) * targets[FLARE_WAVER_ID, 0] + w_waver * wx_f
            targets[FLARE_WAVER_ID, 1] = (1.0 - w_waver) * targets[FLARE_WAVER_ID, 1] + w_waver * wz_f

        # --- Special Recognizable Characters in Zone 1 (00:38 - 00:54) ---
        # Agent 141 (Guy in Beige) standing ~2.5m forward-left/side of the red wall during sec = 38..54
        w_beige = bell(sec, 36.5, 38.5, 52.5, 55.0, peak=1.0)
        if w_beige > 0.001:
            bx_tgt = rx0 - 2.5 + 0.25 * math.sin(sec * 0.8)
            bz_tgt = 11.2 + 0.20 * math.cos(sec * 0.7)
            targets[BEIGE_GUY_ID, 0] = (1.0 - w_beige) * targets[BEIGE_GUY_ID, 0] + w_beige * bx_tgt
            targets[BEIGE_GUY_ID, 1] = (1.0 - w_beige) * targets[BEIGE_GUY_ID, 1] + w_beige * bz_tgt

        # Agent 142 (Guy in White) stepping ~3m ahead of the red front line during sec = 46..54
        w_white = bell(sec, 45.0, 46.8, 53.2, 55.2, peak=1.0)
        if w_white > 0.001:
            wx_tgt = rx0 - 3.1 + 0.20 * math.sin(sec * 1.1)
            wz_tgt = 14.8 + 0.25 * math.cos(sec * 0.9)
            targets[WHITE_STEP_ID, 0] = (1.0 - w_white) * targets[WHITE_STEP_ID, 0] + w_white * wx_tgt
            targets[WHITE_STEP_ID, 1] = (1.0 - w_white) * targets[WHITE_STEP_ID, 1] + w_white * wz_tgt

        # --- Special Foreground Runners / Watchers / Downed Fighter (Zone 2 Clash) ---
        # 1) sec 85..89 (01:25 - 01:29): 3 skirmishers sprint into foreground
        w85 = smoothstep(84.0, 85.4, sec) * (1.0 - smoothstep(88.8, 91.2, sec))
        if w85 > 0.001:
            p85 = [
                (skirm_85_z[0], -9.2 + 1.2 * math.sin(sec * 1.4), 7.2 + 1.1 * math.cos(sec * 1.1)),
                (skirm_85_z[1], -6.8 + 1.0 * math.cos(sec * 1.6), 6.2 + 0.9 * math.sin(sec * 1.3)),
                (skirm_85_r[0], -5.6 + 1.1 * math.sin(sec * 1.5), 8.2 + 0.8 * math.cos(sec * 1.2)),
            ]
            for gid, gx, gz in p85:
                targets[gid, 0] = (1.0 - w85) * targets[gid, 0] + w85 * gx
                targets[gid, 1] = (1.0 - w85) * targets[gid, 1] + w85 * gz

        # 2) sec 98..101 (01:38 - 01:41): 2 Zenit watching + 1 Spartak jogging foreground
        w98 = smoothstep(96.2, 98.0, sec) * (1.0 - smoothstep(101.2, 104.0, sec))
        if w98 > 0.001:
            p98 = [
                (watch_98_z[0], -6.5 + 0.15 * math.sin(sec * 0.7), 7.5),
                (watch_98_z[1], -4.5 + 0.15 * math.cos(sec * 0.6), 7.5),
                (jog_98_r[0], 9.5 + 1.4 * math.sin((sec - 98.0) * 1.1), 7.5 + 0.6 * math.cos((sec - 98.0) * 0.9)),
            ]
            for gid, gx, gz in p98:
                targets[gid, 0] = (1.0 - w98) * targets[gid, 0] + w98 * gx
                targets[gid, 1] = (1.0 - w98) * targets[gid, 1] + w98 * gz

        # 3) sec 118..125 (01:58 - 02:05): 6 scattered foreground runners
        w118 = smoothstep(114.5, 118.0, sec) * (1.0 - smoothstep(125.0, 130.0, sec))
        if w118 > 0.001:
            t118 = max(0.0, sec - 118.0)
            p118 = [
                (runners_118_z[0], -12.5 - 0.35 * t118 + 0.8 * math.sin(sec * 1.2), 6.4 + 0.7 * math.cos(sec * 1.0)),
                (runners_118_z[1], -7.8 + 1.4 * math.sin(sec * 0.9), 8.6 + 0.5 * math.cos(sec * 1.1)),
                (runners_118_z[2], -2.2 + 1.5 * math.cos(sec * 1.1), 5.4 + 0.8 * math.sin(sec * 1.3)),
                (runners_118_r[0], -9.5 + 1.2 * math.sin(sec * 1.3), 7.5 + 0.6 * math.cos(sec * 0.9)),
                (runners_118_r[1], 1.2 + 1.3 * math.cos(sec * 1.0), 8.2 + 0.7 * math.sin(sec * 1.2)),
                (runners_118_r[2], 5.0 + 1.1 * math.sin(sec * 1.2), 6.2 + 0.6 * math.cos(sec * 1.0)),
            ]
            for gid, gx, gz in p118:
                targets[gid, 0] = (1.0 - w118) * targets[gid, 0] + w118 * gx
                targets[gid, 1] = (1.0 - w118) * targets[gid, 1] + w118 * gz

        # 4) Downed fighter (id=1) at (+10.5, 4.2) during sec = 117.5..135.0 (recovering 135..145)
        w_kd = smoothstep(113.5, 117.5, sec) * (1.0 - smoothstep(135.0, 145.0, sec))
        if w_kd > 0.001:
            targets[DOWNED_ID, 0] = (1.0 - w_kd) * targets[DOWNED_ID, 0] + w_kd * 10.5
            targets[DOWNED_ID, 1] = (1.0 - w_kd) * targets[DOWNED_ID, 1] + w_kd * 4.2
        w_grd = smoothstep(113.5, 117.5, sec) * (1.0 - smoothstep(126.0, 132.0, sec))
        if w_grd > 0.001:
            targets[guard_red_id, 0] = (1.0 - w_grd) * targets[guard_red_id, 0] + w_grd * 9.4
            targets[guard_red_id, 1] = (1.0 - w_grd) * targets[guard_red_id, 1] + w_grd * 4.9

        return clamp_to_walkable(targets)

    # --- Run Constrained Density-Preserving Simulation Across All 1940 Frames ---
    print(f"Simulating {N_CROWD} crowd agents across {NUM_FRAMES} frames ({DURATION:.1f}s @ {FPS:.1f} fps)...")
    pos_all = np.zeros((NUM_FRAMES, N_CROWD, 2), dtype=np.float32)
    cur = compute_targets(0.0)
    cur = apply_repulsion(cur, min_dist=0.52, iters=8, strength=0.45)
    pos_all[0] = cur

    for t in range(1, NUM_FRAMES):
        sec = t / FPS
        tgt = compute_targets(sec)

        # Spring tracking (gradual acceleration during scatter, responsive during charges)
        if 75.0 <= sec <= 80.0:
            k_track = 0.42
        elif 115.0 <= sec <= 165.0:
            k_track = 0.24
        elif 232.0 <= sec <= 262.0:
            k_track = 0.36
        else:
            k_track = 0.30
        step_vec = k_track * (tgt - cur)
        # Natural human sprint speed cap (<= 0.90 m/frame = 4.5 m/s) during scatter/pursuit -> zero snapping!
        if sec >= 114.0:
            step_len = np.hypot(step_vec[:, 0], step_vec[:, 1])
            max_step = 0.90
            over = step_len > max_step
            if np.any(over):
                scale = max_step / np.maximum(step_len[over], 1e-6)
                step_vec[over, 0] *= scale
                step_vec[over, 1] *= scale
        nxt = cur + step_vec

        # Lock downed fighter cleanly on asphalt during sec 117.5..135.0
        if DOWNED_START_SEC <= sec <= 135.0:
            nxt[DOWNED_ID, 0] = 10.5
            nxt[DOWNED_ID, 1] = 4.2

        clamp_to_walkable(nxt)
        nxt = apply_repulsion(nxt, min_dist=0.50, iters=3, strength=0.44)

        if DOWNED_START_SEC <= sec <= 135.0:
            nxt[DOWNED_ID, 0] = 10.5
            nxt[DOWNED_ID, 1] = 4.2
        if 308.0 <= sec <= 347.0:
            w_p = bell(sec, 308.0, 316.0, 343.0, 347.0, peak=1.0)
            px_k = interp_knots(sec, panama_x_knots)
            pz_k = interp_knots(sec, panama_z_knots)
            nxt[PANAMA_ID, 0] = (1.0 - w_p) * nxt[PANAMA_ID, 0] + w_p * px_k
            nxt[PANAMA_ID, 1] = (1.0 - w_p) * nxt[PANAMA_ID, 1] + w_p * pz_k

        pos_all[t] = nxt
        cur = nxt

    # Gaussian temporal smoothing (sigma = 1.0 frame = 0.2s) for buttery motion
    print("Applying Gaussian temporal smoothing (sigma=1.0) & final walkable/repulsion pass...")
    for i in range(N_CROWD):
        pos_all[:, i, 0] = gaussian_filter(pos_all[:, i, 0], sigma=1.0)
        pos_all[:, i, 1] = gaussian_filter(pos_all[:, i, 1], sigma=1.0)

    for t in range(NUM_FRAMES):
        sec = t / FPS
        clamp_to_walkable(pos_all[t])
        apply_repulsion(pos_all[t], min_dist=0.50, iters=2, strength=0.40)
        clamp_to_walkable(pos_all[t])
        if DOWNED_START_SEC <= sec <= 135.0:
            pos_all[t, DOWNED_ID, 0] = 10.5
            pos_all[t, DOWNED_ID, 1] = 4.2
        if 308.0 <= sec <= 347.0:
            w_p = bell(sec, 308.0, 316.0, 343.0, 347.0, peak=1.0)
            px_k = interp_knots(sec, panama_x_knots)
            pz_k = interp_knots(sec, panama_z_knots)
            pos_all[t, PANAMA_ID, 0] = (1.0 - w_p) * pos_all[t, PANAMA_ID, 0] + w_p * px_k
            pos_all[t, PANAMA_ID, 1] = (1.0 - w_p) * pos_all[t, PANAMA_ID, 1] + w_p * pz_k

    # --- Assemble Full 302-Agent Trajectories & Compute Natural Facing Yaw ---
    traj = np.zeros((NUM_FRAMES, TOTAL_AGENTS, 3), dtype=np.float32)
    traj[:, :N_CROWD, 0] = pos_all[:, :, 0]
    traj[:, :N_CROWD, 1] = pos_all[:, :, 1]

    zen_centroid = np.median(pos_all[:, :N_ZENIT, :], axis=1)
    red_centroid = np.median(pos_all[:, N_ZENIT:N_CROWD, :], axis=1)

    for i in range(N_CROWD):
        xs = traj[:, i, 0]
        zs = traj[:, i, 1]
        vx = np.gradient(xs) * FPS
        vz = np.gradient(zs) * FPS
        spd = np.hypot(vx, vz)
        opp = red_centroid if i < N_ZENIT else zen_centroid

        move_yaw = np.arctan2(-vz, vx)
        face_yaw = np.arctan2(-(opp[:, 1] - zs), opp[:, 0] - xs)
        w_move = np.clip((spd - 0.30) / 0.45, 0.0, 1.0)
        cy_vec = (1.0 - w_move) * np.sin(face_yaw) + w_move * np.sin(move_yaw)
        cx_vec = (1.0 - w_move) * np.cos(face_yaw) + w_move * np.cos(move_yaw)
        cx_vec = gaussian_filter(cx_vec, sigma=1.4)
        cy_vec = gaussian_filter(cy_vec, sigma=1.4)
        # Wrap cleanly to [-pi, pi] so Int16 (scale 1000 -> [-3142, 3142]) never overflows!
        traj[:, i, 2] = np.arctan2(cy_vec, cx_vec)

    # Guard red fighter faces downed fighter while standing near him
    f_kd0 = int(round(DOWNED_START_SEC * FPS))
    f_kd1 = int(round(127.0 * FPS))
    dx_g = 10.5 - traj[f_kd0:f_kd1, guard_red_id, 0]
    dz_g = 4.2 - traj[f_kd0:f_kd1, guard_red_id, 1]
    traj[f_kd0:f_kd1, guard_red_id, 2] = np.arctan2(-dz_g, dx_g)

    # --- 2 Lawn Spectators (upper lawn in Zone 2) ---
    for t in range(NUM_FRAMES):
        sec = t / FPS
        rel = max(0.0, sec - 65.0)
        traj[t, N_CROWD, 0] = -2.8 + 0.12 * min(rel, 12.0) - 0.05 * min(35.0, max(0.0, rel - 14.0))
        traj[t, N_CROWD, 1] = 22.8 + 0.04 * min(12.0, max(0.0, rel - 13.0))
        traj[t, N_CROWD, 2] = math.pi * 0.5
        traj[t, N_CROWD + 1, 0] = 1.6 - 0.09 * min(rel, 12.0) + 0.06 * min(35.0, max(0.0, rel - 14.0))
        traj[t, N_CROWD + 1, 1] = 23.2 + 0.04 * min(12.0, max(0.0, rel - 13.0))
        traj[t, N_CROWD + 1, 2] = math.pi * 0.5

    # --- Agent Metadata (302 agents) ---
    zen_palette = [
        "#181b20", "#22262e", "#2c313b", "#14161a", "#374151",
        "#1e293b", "#263348", "#4b5563", "#d1d5db", "#e5e7eb",
        "#1f242d", "#2d3440", "#111317", "#6b7280", "#f3f4f6",
    ]
    zen_pants = ["#1e293b", "#334155", "#3b5270", "#111827", "#475569", "#1f2937"]
    red_shirts = ["#c81e1e", "#dc2626", "#b91c1c", "#ef4444", "#991b1b", "#d93829", "#e11d48"]
    red_nonred_shirts = ["#e2e8f0", "#1f242c", "#64748b", "#1e3a5f"]
    red_pants = ["#1f2937", "#374151", "#2c3e50", "#111827", "#4b5563"]

    # Pick 25 extra Spartak agents (plus 3 named non-red: 140, 141, 142 -> 28/160 = 17.5%)
    # Exclude idx 3 (FLARE_WAVER_ID = 143) so he is guaranteed to wear a Spartak red shirt!
    nonred_candidates = np.arange(4, N_SPARTAK)
    nonred_extra_idx = set(int(x) for x in rng.choice(nonred_candidates, size=25, replace=False))

    agents_meta = []
    for i in range(N_ZENIT):
        shirt = "#22c55e" if i == GREEN_SHIRT_ID else zen_palette[int(rng.integers(0, len(zen_palette)))]
        agents_meta.append({
            "id": i,
            "team": "zenit",
            "shirt": shirt,
            "pants": zen_pants[int(rng.integers(0, len(zen_pants)))],
            "height": round(float(rng.uniform(1.68, 1.88)), 2),
            "phase": round(float(rng.uniform(0.0, 6.28)), 2),
        })

    for i in range(N_SPARTAK):
        gid = N_ZENIT + i
        phase = round(float(rng.uniform(0.0, 6.28)), 2)
        if gid == PANAMA_ID:
            # 2.02m Giant in White Panama right in the very front row of Spartak
            agents_meta.append({
                "id": gid,
                "team": "spartak",
                "shirt": "#e8eaed",
                "pants": "#181c22",
                "height": 2.02,
                "phase": phase,
                "panama": True,
            })
        elif gid == BEIGE_GUY_ID:
            # Guy in Beige standing slightly aside at 00:40-00:52
            agents_meta.append({
                "id": gid,
                "team": "spartak",
                "shirt": "#c9bca6",
                "pants": "#23272e",
                "height": 1.82,
                "phase": phase,
            })
        elif gid == WHITE_STEP_ID:
            # Guy in White stepping out ahead of red wall at 00:47-00:54
            agents_meta.append({
                "id": gid,
                "team": "spartak",
                "shirt": "#f1f5f9",
                "pants": "#2c3e55",
                "height": 1.80,
                "phase": phase,
            })
        else:
            shirt = (
                red_nonred_shirts[int(rng.integers(0, len(red_nonred_shirts)))]
                if i in nonred_extra_idx
                else red_shirts[int(rng.integers(0, len(red_shirts)))]
            )
            agents_meta.append({
                "id": gid,
                "team": "spartak",
                "shirt": shirt,
                "pants": red_pants[int(rng.integers(0, len(red_pants)))],
                "height": round(float(rng.uniform(1.68, 1.88)), 2),
                "phase": phase,
            })

    agents_meta.append({"id": N_CROWD, "team": "civilian", "shirt": "#1f2937", "pants": "#111827", "height": 1.76, "phase": 0.4})
    agents_meta.append({"id": N_CROWD + 1, "team": "civilian", "shirt": "#e5e7eb", "pants": "#1f2937", "height": 1.74, "phase": 2.1})

    return traj, agents_meta


def main():
    traj, agents_meta = build_simulation()

    # --- Strict Okkervil River & Ледовый мост Safety Verification ---
    # ZERO agents may EVER be in 66.5 < X < 87.5 unless strictly on Ледовый мост (Z in [-26.2, -21.8])!
    xs_all = traj[:, :N_CROWD, 0]
    zs_all = traj[:, :N_CROWD, 1]
    in_river_mask = (xs_all > 66.5) & (xs_all < 87.5) & ((zs_all < -26.2) | (zs_all > -21.8))
    river_violations = int(in_river_mask.sum())
    if river_violations > 0:
        raise RuntimeError(f"OKKERVIL RIVER VIOLATION: {river_violations} agent-frames in water (66.5 < X < 87.5, Z not in [-26.2, -21.8])!")

    # Verify Event 1 two-block gap at sec = 60.0
    f60 = int(round(60.0 * FPS))
    front_min_x = float(traj[f60, :85, 0].min())
    rear_max_x = float(traj[f60, 85:140, 0].max())
    block_gap = front_min_x - rear_max_x
    print(f"\nEvent 1 Check (sec=60.0): Front[0..84] minX={front_min_x:.2f}, Rear[85..139] maxX={rear_max_x:.2f}, gap={block_gap:.2f}m")

    # Verify Agent 140 zero-teleporting during sec = 310..350
    f310, f350 = int(round(310.0 * FPS)), int(round(350.0 * FPS))
    p140 = traj[f310:f350 + 1, PANAMA_ID, :2]
    step_d = np.hypot(np.diff(p140[:, 0]), np.diff(p140[:, 1]))
    print(
        f"Agent 140 Check (sec=310..350): max step={step_d.max():.2f}m/frame | "
        f"320s=({traj[int(320*FPS), PANAMA_ID, 0]:.2f},{traj[int(320*FPS), PANAMA_ID, 1]:.2f}) -> "
        f"328s=({traj[int(328*FPS), PANAMA_ID, 0]:.2f},{traj[int(328*FPS), PANAMA_ID, 1]:.2f}) -> "
        f"337s=({traj[int(337*FPS), PANAMA_ID, 0]:.2f},{traj[int(337*FPS), PANAMA_ID, 1]:.2f}) -> "
        f"343s=({traj[int(343*FPS), PANAMA_ID, 0]:.2f},{traj[int(343*FPS), PANAMA_ID, 1]:.2f})"
    )

    # Verify organic staggered scatter (sec = 115..160) max speed & south fan-out toward Ледовый дворец
    f115, f160 = int(round(115.0 * FPS)), int(round(160.0 * FPS))
    p_sc = traj[f115:f160 + 1, :N_CROWD, :2]
    sc_spd = np.hypot(np.diff(p_sc[:, :, 0], axis=0), np.diff(p_sc[:, :, 1], axis=0)) * FPS
    f142 = int(round(142.0 * FPS))
    rr142_z = traj[f142, 235:300, 1]
    zc142_z = traj[f142, 0:95, 1]
    print(
        f"Scatter Check (sec=115..160): max_spd={sc_spd.max():.2f}m/s, p99_spd={np.percentile(sc_spd, 99):.2f}m/s | "
        f"at 142s R_retreat Z:[{rr142_z.min():.1f},{rr142_z.max():.1f}], Z_chase Z:[{zc142_z.min():.1f},{zc142_z.max():.1f}]"
    )

    # Print key milestone diagnostics
    print("\n--- Key Timeline Diagnostics ---")
    for sec_chk in [0, 44, 50, 65, 78, 83, 102, 120, 150, 185, 215, 245, 265, 310, 345, 375, 387]:
        t_chk = min(int(round(sec_chk * FPS)), NUM_FRAMES - 1)
        p_t = traj[t_chk, :N_CROWD, :2]
        zx, zz = p_t[:N_ZENIT, 0], p_t[:N_ZENIT, 1]
        rx, rz = p_t[N_ZENIT:N_CROWD, 0], p_t[N_ZENIT:N_CROWD, 1]
        dmat = np.hypot(p_t[:, None, 0] - p_t[None, :, 0], p_t[:, None, 1] - p_t[None, :, 1])
        np.fill_diagonal(dmat, 999.0)
        mp = float(dmat.min())
        print(
            f"  t={t_chk/FPS:5.1f}s | Zenit X:[{zx.min():5.1f},{zx.max():5.1f}] Z:[{zz.min():4.1f},{zz.max():4.1f}] | "
            f"Spartak X:[{rx.min():5.1f},{rx.max():5.1f}] Z:[{rz.min():4.1f},{rz.max():4.1f}] | min_d={mp:.2f}m"
        )

    # --- Quantize & Write Binary Trajectories (Int16 little-endian) ---
    q = np.empty((NUM_FRAMES, TOTAL_AGENTS, 3), dtype=np.int16)
    q[:, :, 0] = np.clip(np.rint(traj[:, :, 0] * SCALE_POS), -32767, 32767).astype(np.int16)
    q[:, :, 1] = np.clip(np.rint(traj[:, :, 1] * SCALE_POS), -32767, 32767).astype(np.int16)
    q[:, :, 2] = np.clip(np.rint(traj[:, :, 2] * SCALE_YAW), -32767, 32767).astype(np.int16)

    q_le = q.astype("<i2", copy=False)
    q_le.tofile(OUT_BIN)

    expected_bytes = NUM_FRAMES * TOTAL_AGENTS * 3 * 2
    actual_bytes = OUT_BIN.stat().st_size
    assert actual_bytes == expected_bytes, f"Binary size mismatch: {actual_bytes} != {expected_bytes}"

    # Verify quantized binary also has ZERO Okkervil river violations!
    q_read = np.fromfile(OUT_BIN, dtype="<i2").reshape((NUM_FRAMES, TOTAL_AGENTS, 3))
    qx = q_read[:, :N_CROWD, 0] / SCALE_POS
    qz = q_read[:, :N_CROWD, 1] / SCALE_POS
    q_river_viol = int(((qx > 66.5) & (qx < 87.5) & ((qz < -26.2) | (qz > -21.8))).sum())
    assert q_river_viol == 0, f"Quantized binary has {q_river_viol} Okkervil river violations!"

    # --- Build & Write scene_meta.json ---
    vehicles = build_vehicles(NUM_FRAMES, FPS)
    smoke = build_smoke_series(NUM_FRAMES, FPS)
    flare_arc = build_flare_arc(NUM_FRAMES, FPS)
    camera_track = build_camera_track(NUM_FRAMES, FPS)

    scene_meta = {
        "meta": {
            "source_clip": "00:00 - 06:28 (полное видео)",
            "fps": FPS,
            "num_frames": NUM_FRAMES,
            "duration": DURATION,
            "zenit_count": N_ZENIT,
            "spartak_count": N_SPARTAK,
            "civilian_count": N_CIV,
            "binary_url": "data/trajectories.bin",
            "scale_pos": SCALE_POS,
            "scale_yaw": SCALE_YAW,
            "downed_id": DOWNED_ID,
            "downed_start_sec": DOWNED_START_SEC,
            "downed_end_sec": DOWNED_END_SEC,
            "green_shirt_id": GREEN_SHIRT_ID,
            "panama_id": PANAMA_ID,
            "flare_waver_id": FLARE_WAVER_ID,
        },
        "agents": agents_meta,
        "vehicles": vehicles,
        "smoke": smoke,
        "flare_arc": flare_arc,
        "camera_track": camera_track,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(scene_meta, f, separators=(",", ":"), ensure_ascii=False)

    json_bytes = OUT_JSON.stat().st_size
    red_set = {"#c81e1e", "#dc2626", "#b91c1c", "#ef4444", "#991b1b", "#d93829", "#e11d48"}
    nonred_count = sum(1 for a in agents_meta[N_ZENIT:N_CROWD] if a["shirt"] not in red_set)
    print(f"\nSUCCESS!")
    print(f"  {OUT_BIN} : {actual_bytes:,} bytes ({actual_bytes / (1024*1024):.2f} MB)")
    print(f"  {OUT_JSON}: {json_bytes:,} bytes ({json_bytes / 1024:.1f} KB)")
    print(f"  Okkervil river violations (float & quantized): 0")
    print(f"  Spartak non-red shirts: {nonred_count}/{N_SPARTAK} ({100.0*nonred_count/N_SPARTAK:.1f}%)")
    print(f"  Panama Giant: id={PANAMA_ID} (h={agents_meta[PANAMA_ID]['height']}m, panama={agents_meta[PANAMA_ID].get('panama')})")
    print(f"  Beige Guy: id={BEIGE_GUY_ID} ({agents_meta[BEIGE_GUY_ID]['shirt']}) | White Step-out: id={WHITE_STEP_ID} ({agents_meta[WHITE_STEP_ID]['shirt']})")
    print(f"  Downed fighter: id={DOWNED_ID} ({DOWNED_START_SEC}s..{DOWNED_END_SEC}s) | Green shirt: id={GREEN_SHIRT_ID} ({agents_meta[GREEN_SHIRT_ID]['shirt']})")


if __name__ == "__main__":
    main()
