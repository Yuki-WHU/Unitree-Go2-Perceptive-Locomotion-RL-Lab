"""Realistic 26m x 26m Comprehensive Outdoor & Building Arena for Unitree Go2 Perceptive Locomotion.

Combines a high-resolution procedural <hfield> (exact 0.0000 m physics/query parity) with crisp
rigid <geom type="box"> architecture and non-colliding decorative props (`decor_props`):
  - T1 Center Plaza (0, 0)       : Warm tiled medallion plaza & brick planters
  - T2 North Stairwell (+Y)      : 19.5 cm + 8 x 16.0 cm high stairwell with cheek walls
  - T3 2F Balcony & 13° ADA Ramp : 1.475 m elevated deck looping smoothly back down via <hfield> ramp
  - T4 East Standard Zone (+X)   : 14 cm x 30 cm up/down stairs + 6 cm speed bumps + 13 cm EUR pallets
  - T5 South Urban Street (-Y)   : Asphalt road, zebra crosswalk, 13 cm curb, 0.80 m narrow corridor & bollards
  - T6 West Park Trail (-X)      : 12-17° rolling <hfield> hills, creek, wooden footbridge & 4-18 cm rubble
  - T7 NW Slippery Ice (-X, +Y)  : Ultra-low-friction ice/puddle zone (mu = 0.08)
"""

from __future__ import annotations

import math
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


# Teleport presets: (short_label, x, y, ground_z, yaw_deg)
TELEPORT_PRESETS: list[tuple[str, float, float, float, float]] = [
    ("T1 Center Boxes", 0.0, 0.0, 0.00, 0.0),
    ("T2 19.5cm Stairs", -0.80, 3.60, 0.00, 90.0),
    ("T3 2F Deck + Ramp", 7.40, 9.55, 1.475, -90.0),
    ("T4 14cm Stairs", 3.60, -1.50, 0.00, 0.0),
    ("T5 Curb + Corridor", -2.60, -7.82, 0.13, 180.0),
    ("T6 Hill + Bridge", -4.10, 0.00, 0.00, 180.0),
    ("T7 Ice (mu=0.08)", -7.30, 7.50, 0.03, 0.0),
]


def _fractal_noise(
    n: int,
    rng: np.random.Generator,
    sigmas=(26.0, 11.0, 4.5, 1.6),
    weights=(0.55, 0.27, 0.13, 0.05),
) -> np.ndarray:
    acc = np.zeros((n, n), dtype=np.float64)
    for sig, w in zip(sigmas, weights):
        raw = rng.standard_normal((n, n))
        sm = gaussian_filter(raw, sigma=sig, mode="reflect")
        sm = (sm - sm.mean()) / (sm.std() + 1e-8)
        acc += w * sm
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-8)
    return acc


def _box(
    name: str,
    cx: float,
    cy: float,
    cz: float,
    hx: float,
    hy: float,
    hz: float,
    rgba: str,
    friction: str = "1.0 0.005 0.0001",
    priority: int | None = None,
    decor: bool = False,
) -> str:
    extra = ""
    if priority is not None:
        extra += f' priority="{priority}"'
    if decor:
        extra += ' contype="0" conaffinity="0"'
    return (
        f'      <geom name="{name}" type="box" pos="{cx:.3f} {cy:.3f} {cz:.4f}" '
        f'size="{hx:.3f} {hy:.3f} {hz:.4f}" rgba="{rgba}" friction="{friction}"{extra}/>'
    )


def build_realistic_park_scene(assets_dir: str, seed: int = 42) -> tuple[str, np.ndarray, float, float]:
    """Generate `scene_realistic_park.xml`, `realistic_park_hf.png`, and `realistic_park_tex.png`.

    Returns:
        (xml_path, H_exact_meters, half_extent_xy, Z_MAX)
    """
    rng = np.random.default_rng(seed)
    N = 521  # exact 5 cm grid over 26 m x 26 m
    R = 13.0
    H_BALCONY = 0.195 + 8 * 0.160  # 1.475 m

    xs = np.linspace(-R, R, N)
    ys = np.linspace(-R, R, N)
    XX, YY = np.meshgrid(xs, ys)  # axis 0 = y, axis 1 = x

    def smooth_box(x0, x1, y0, y1, margin=0.6):
        mx = np.clip((XX - x0) / margin, 0.0, 1.0) * np.clip((x1 - XX) / margin, 0.0, 1.0)
        my = np.clip((YY - y0) / margin, 0.0, 1.0) * np.clip((y1 - YY) / margin, 0.0, 1.0)
        m = mx * my
        return m * m * (3.0 - 2.0 * m)

    H = np.zeros((N, N), dtype=np.float64)

    # 1. West Park Rolling Hills (<hfield>, x in [-12.2, -7.8], y in [-5.4, 0.6], 12-17 deg slopes)
    m_hill = smooth_box(-12.2, -7.8, -5.4, 0.6, margin=0.85)
    f_hill = _fractal_noise(N, rng, sigmas=(24.0, 10.0, 4.0, 1.4), weights=(0.55, 0.25, 0.14, 0.06))
    dome = np.exp(-(((XX - (-10.0)) / 2.2) ** 2 + ((YY - (-2.4)) / 2.6) ** 2))
    H += m_hill * (0.62 * dome + 0.28 * f_hill)

    # Keep all flat & rigid-box zones strictly z = 0 before adding the exact ADA ramp
    keep_flat = (
        smooth_box(-3.6, 3.6, -3.6, 3.6, margin=0.30)       # central plaza
        + smooth_box(-3.0, 9.2, 1.2, 12.2, margin=0.30)     # north stairwell + balcony + ramp footprint
        + smooth_box(3.2, 11.6, -5.8, 0.4, margin=0.30)     # east stairs + speed bumps/pallets
        + smooth_box(-12.4, 12.4, -12.6, -5.6, margin=0.30) # south urban street + sidewalk
        + smooth_box(-12.2, -4.0, 0.6, 10.4, margin=0.30)   # rubble + ice + bridge landing
        + smooth_box(-7.8, -4.6, -5.4, 1.6, margin=0.25)    # creek & wooden bridge
    )
    H *= np.clip(1.0 - keep_flat, 0.0, 1.0)

    # 2. Smooth 13.3-deg ADA Wheelchair Ramp baked EXACTLY into <hfield>
    #    x in [6.2, 8.6], y in [1.40, 7.65] climbs 0.00 m -> 1.475 m; y in (7.65, 8.05] sits 6 mm
    #    underneath balcony_deck (which starts at y = 7.65) -> ZERO pit and ZERO Z-fighting!
    in_ramp = (XX >= 6.20) & (XX <= 8.60) & (YY >= 1.40) & (YY <= 8.05)
    ramp_t = np.clip((YY - 1.40) / (7.65 - 1.40), 0.0, 1.0)
    ramp_h = np.where(YY > 7.66, H_BALCONY - 0.006, ramp_t * H_BALCONY)
    H = np.where(in_ramp, ramp_h, H)

    # Exact MuJoCo PNG hfield quantization: Z_MAX = H.max() guarantees 0.0000 m physics/query parity!
    Z_MAX = max(float(H.max()), 0.10)
    h_u8 = np.clip(np.round((H / Z_MAX) * 255.0), 0, 255).astype(np.uint8)
    H_exact = (h_u8.astype(np.float64) / 255.0) * Z_MAX

    png_dir = os.path.join(assets_dir, "assets")
    os.makedirs(png_dir, exist_ok=True)
    hf_png = os.path.join(png_dir, "realistic_park_hf.png")
    Image.fromarray(np.flipud(h_u8), mode="L").save(hf_png)

    # 3. High-Res Procedural Architectural & Natural RGB Texture (521 x 521)
    tex = np.zeros((N, N, 3), dtype=np.float64)
    # Base campus lawn: rich natural forest-park green with subtle grass grain
    grass_var = _fractal_noise(N, rng, sigmas=(14.0, 4.0, 1.2), weights=(0.5, 0.3, 0.2))
    tex[:, :, 0] = 66 + 24 * grass_var
    tex[:, :, 1] = 104 + 34 * grass_var
    tex[:, :, 2] = 56 + 18 * grass_var

    # Hills earthy rock/moss tint
    h_frac = np.clip(H_exact / 0.85, 0.0, 1.0)
    for c, base_c, gain in [(0, 96, 52), (1, 114, 42), (2, 74, 34)]:
        tex[:, :, c] = tex[:, :, c] * (1.0 - m_hill) + (base_c + gain * h_frac + 18 * f_hill) * m_hill

    # Central stone plaza + connecting walkways (warm tiled sandstone)
    tile_chk = ((np.floor(XX * 2.0) + np.floor(YY * 2.0)) % 2 == 0).astype(np.float64)
    tile_r = 152 + 16 * tile_chk
    tile_g = 146 + 16 * tile_chk
    tile_b = 134 + 14 * tile_chk
    in_plaza = (
        ((np.abs(XX) <= 2.9) & (np.abs(YY) <= 2.9))
        | ((XX >= -2.2) & (XX <= 0.6) & (YY >= 2.8) & (YY <= 5.0))
        | ((XX >= -1.6) & (XX <= 1.6) & (YY >= -6.2) & (YY <= -2.8))
        | ((XX >= 2.8) & (XX <= 11.0) & (YY >= -3.0) & (YY <= 0.2))
        | ((XX >= -5.2) & (XX <= -2.8) & (YY >= -1.6) & (YY <= 1.6))
        | ((XX >= 5.6) & (XX <= 9.2) & (YY >= -0.4) & (YY <= 2.0))
    )
    for c, tc in enumerate((tile_r, tile_g, tile_b)):
        tex[:, :, c] = np.where(in_plaza, tc, tex[:, :, c])

    # Central plaza circular medallion ring
    r_cent = np.sqrt(XX * XX + YY * YY)
    in_ring = (r_cent >= 1.15) & (r_cent <= 1.45)
    for c, val in enumerate((138, 114, 96)):
        tex[:, :, c] = np.where(in_ring, val, tex[:, :, c])

    # ADA Wheelchair Ramp: architectural slate-blue with subtle bright chevron stripes
    chev = ((YY - 1.4) % 0.9 < 0.14) & (np.abs(XX - 7.4) < 0.75)
    for c, (bc, cc) in enumerate([(72, 224), (112, 232), (156, 240)]):
        tex[:, :, c] = np.where(in_ramp, np.where(chev, cc, bc), tex[:, :, c])

    # SE industrial concrete bay (speed bumps + pallets)
    in_se = (XX >= 4.2) & (XX <= 10.6) & (YY >= -5.4) & (YY <= -3.0)
    for c, val in enumerate((102, 108, 116)):
        tex[:, :, c] = np.where(in_se, val, tex[:, :, c])

    # South urban asphalt road
    in_road = (XX >= -12.0) & (XX <= 12.0) & (YY >= -12.4) & (YY <= -9.6)
    for c, val in enumerate((46, 50, 56)):
        tex[:, :, c] = np.where(in_road, val, tex[:, :, c])

    # Creek water (blue-teal gradient under wooden bridge)
    in_creek = (XX >= -7.1) & (XX <= -5.5) & (YY >= -5.0) & (YY <= 1.4)
    for c, val in enumerate((38, 134, 186)):
        tex[:, :, c] = np.where(in_creek, val, tex[:, :, c])

    tex_u8 = np.clip(tex, 0, 255).astype(np.uint8)
    tex_png = os.path.join(png_dir, "realistic_park_tex.png")
    Image.fromarray(np.flipud(tex_u8), mode="RGB").save(tex_png)

    # 4. Physical Static Boxes (directly under <worldbody>, exact FastWorldHeightMap parity!)
    phys: list[str] = []
    decor: list[str] = []

    # --- Zone 1 (North +Y): High Stairwell (19.5 + 8x16cm) + 2F Balcony + Ramp Walls ---
    # 9 steps: y starts at 4.80, tread 0.322 -> ends at 7.698; x in [-2.15, +0.55] (width 2.70m, cx=-0.80)
    for k in range(9):
        h = 0.195 + 0.160 * k
        yc = 4.80 + (k + 0.5) * 0.322
        rgba = "0.86 0.80 0.72 1" if k % 2 == 0 else "0.62 0.52 0.44 1"
        phys.append(_box(f"real_s{k}", -0.80, yc, h / 2.0, 1.35, 0.161, h / 2.0, rgba))
        # Yellow anti-slip stair nosing (decor)
        decor.append(_box(f"real_nose_{k}", -0.80, yc - 0.145, h + 0.003, 1.33, 0.015, 0.003, "0.95 0.78 0.15 1", decor=True))

    # Concrete stairwell side cheek walls (bounding the real stairwell cleanly)
    phys.append(_box("stair_wall_l", -2.28, 6.25, 0.95, 0.13, 1.55, 0.95, "0.46 0.49 0.54 1"))
    phys.append(_box("stair_wall_r", 0.68, 6.25, 0.95, 0.13, 1.55, 0.95, "0.46 0.49 0.54 1"))

    # 2nd-floor Mezzanine Balcony Deck (x in [-2.40, +8.80], y in [7.65, 11.40], z = 1.475 m)
    phys.append(_box("balcony_deck", 3.20, 9.525, H_BALCONY / 2.0, 5.60, 1.875, H_BALCONY / 2.0, "0.74 0.76 0.79 1"))
    # Balcony perimeter safety parapets (+0.75 m above deck -> top 2.225 m)
    par_h = H_BALCONY + 0.75
    phys.append(_box("balcony_back", 3.20, 11.50, par_h / 2.0, 5.70, 0.12, par_h / 2.0, "0.44 0.48 0.53 1"))
    phys.append(_box("balcony_west", -2.48, 9.55, par_h / 2.0, 0.12, 1.95, par_h / 2.0, "0.44 0.48 0.53 1"))
    phys.append(_box("balcony_east", 8.88, 9.55, par_h / 2.0, 0.12, 1.95, par_h / 2.0, "0.44 0.48 0.53 1"))
    # Front parapet between stairwell right wall (x=0.81) and ramp left edge (x=6.15)
    phys.append(_box("balcony_front_mid", 3.48, 7.62, par_h / 2.0, 2.67, 0.10, par_h / 2.0, "0.44 0.48 0.53 1"))
    # Low side guard walls along the 13.2-deg ADA ramp (x=6.08 and x=8.72, y in [1.4, 7.7])
    phys.append(_box("ramp_guard_l", 6.08, 4.55, 0.90, 0.10, 3.15, 0.90, "0.48 0.52 0.58 1"))
    phys.append(_box("ramp_guard_r", 8.72, 4.55, 0.90, 0.10, 3.15, 0.90, "0.48 0.52 0.58 1"))

    # --- Zone 2 (East +X): Standard 14cm x 30cm Up & Down Stairs (y in [-2.7, -0.3], cx=4.6..10.8) ---
    for k in range(8):
        h = (k + 1) * 0.14
        xc = 4.60 + (k + 0.5) * 0.30
        rgba = "0.84 0.87 0.90 1" if k % 2 == 0 else "0.38 0.49 0.62 1"
        phys.append(_box(f"s14_u{k}", xc, -1.50, h / 2.0, 0.15, 1.20, h / 2.0, rgba))
    h_t14 = 8 * 0.14
    phys.append(_box("s14_top", 4.60 + 8 * 0.30 + 0.65, -1.50, h_t14 / 2.0, 0.65, 1.20, h_t14 / 2.0, "0.52 0.64 0.54 1"))
    for k in range(7):
        h = (7 - k) * 0.14
        xc = 4.60 + 8 * 0.30 + 1.30 + (k + 0.5) * 0.30
        rgba = "0.84 0.87 0.90 1" if k % 2 == 0 else "0.38 0.49 0.62 1"
        phys.append(_box(f"s14_d{k}", xc, -1.50, h / 2.0, 0.15, 1.20, h / 2.0, rgba))

    # --- Zone 2b (SE): Rubber Speed Bumps (6 cm) & Wooden EUR Pallets (12.5-13.5 cm) ---
    for i, sx in enumerate((5.0, 6.3)):
        phys.append(_box(f"speedbump_{i}", sx, -4.20, 0.03, 0.18, 1.05, 0.03, "0.94 0.74 0.12 1"))
        decor.append(_box(f"sb_stripe_{i}", sx, -4.20, 0.061, 0.06, 1.04, 0.002, "0.10 0.12 0.14 1", decor=True))
    for i, (px, py, ph) in enumerate([(7.7, -4.6, 0.125), (9.2, -3.7, 0.135), (7.8, -3.5, 0.115)]):
        phys.append(_box(f"pallet_{i}", px, py, ph / 2.0, 0.55, 0.45, ph / 2.0, "0.66 0.44 0.24 1"))

    # --- Zone 3 (South -Y): Urban Street + 13cm Sidewalk + Zebra Crosswalk + 0.80m Narrow Corridor ---
    # Raised 13 cm concrete sidewalk: x in [-11.5, +11.5], y in [-9.6, -6.2]
    phys.append(_box("sidewalk_main", 0.0, -7.90, 0.065, 11.50, 1.70, 0.065, "0.62 0.64 0.66 1"))
    # 6 cm curb-cut landing step at zebra crosswalk (x in [-1.2, 1.2], y in [-10.0, -9.6])
    phys.append(_box("curb_cut", 0.0, -9.80, 0.03, 1.20, 0.20, 0.03, "0.56 0.58 0.60 1"))
    # Yellow tactile blind-guidance strip along sidewalk edge (decor)
    decor.append(_box("tactile_strip", 0.0, -9.35, 0.132, 11.30, 0.14, 0.002, "0.94 0.78 0.16 1", decor=True))
    # Zebra crosswalk white stripes on asphalt road (decor)
    for k in range(6):
        decor.append(_box(f"zebra_{k}", -1.12 + k * 0.45, -11.0, 0.004, 0.13, 1.15, 0.004, "0.95 0.96 0.98 1", decor=True))
    # Dashed road lane centerline (decor)
    for lx in (-9.5, -6.8, -4.1, 4.1, 6.8, 9.5):
        decor.append(_box(f"lane_{lx:.1f}", lx, -11.0, 0.004, 0.85, 0.07, 0.004, "0.92 0.92 0.92 1", decor=True))

    # 0.80 m clear-width narrow corridor on West sidewalk (tests rel_h > 0.40m wall filter!)
    # Wall half-width = 0.10m; center y = -7.82 -> walls at -7.32 and -8.32 -> exact 0.80 m clear gap!
    phys.append(_box("corr_wall_n", -6.20, -7.32, 0.13 + 0.45, 2.30, 0.10, 0.45, "0.46 0.50 0.56 1"))
    phys.append(_box("corr_wall_s", -6.20, -8.32, 0.13 + 0.45, 2.30, 0.10, 0.45, "0.46 0.50 0.56 1"))
    # Stone bollards on East sidewalk (0.85 m gaps)
    for i, by in enumerate((-8.80, -7.80, -6.80)):
        phys.append(_box(f"bollard_{i}", 3.50, by, 0.13 + 0.34, 0.13, 0.13, 0.34, "0.48 0.50 0.54 1"))

    # --- Zone 4 (West -X): Wooden Footbridge over Creek + 4-18cm Rubble Stepping Stones ---
    # Gentle entry lips (6cm -> 12cm deck) spanning creek x in [-7.6, -5.0], y in [-0.9, +0.9]
    phys.append(_box("bridge_lip_e", -4.85, 0.0, 0.03, 0.16, 0.90, 0.03, "0.56 0.36 0.18 1"))
    phys.append(_box("bridge_deck", -6.30, 0.0, 0.06, 1.30, 0.90, 0.06, "0.60 0.38 0.20 1"))
    phys.append(_box("bridge_lip_w", -7.75, 0.0, 0.03, 0.16, 0.90, 0.03, "0.56 0.36 0.18 1"))
    # Bridge wooden side curbs
    phys.append(_box("bridge_curb_n", -6.30, 0.96, 0.16, 1.32, 0.07, 0.16, "0.44 0.26 0.12 1"))
    phys.append(_box("bridge_curb_s", -6.30, -0.96, 0.16, 1.32, 0.07, 0.16, "0.44 0.26 0.12 1"))

    # Discrete 4-18 cm rubble / stepping stones (x in [-11.4, -8.2], y in [1.4, 4.2])
    r_grid = 0.52
    for ix in range(6):
        for iy in range(5):
            bh = float(rng.uniform(0.04, 0.18))
            xc = -11.2 + ix * r_grid
            yc = 1.6 + iy * r_grid
            sh = 0.44 + 0.36 * (bh / 0.18)
            phys.append(_box(f"rub_{ix}_{iy}", xc, yc, bh / 2.0, 0.23, 0.23, bh / 2.0, f"{sh:.2f} {sh*0.96:.2f} {sh*0.90:.2f} 1"))

    # --- Zone 5 (NW -X, +Y): Slippery Ice / Wet Puddle Zone (mu = 0.08, priority=2) ---
    phys.append(_box("ice_board", -7.30, 7.50, 0.015, 2.70, 2.10, 0.015, "0.62 0.87 0.98 0.92", friction="0.08 0.002 0.0001", priority=2))
    decor.append(_box("ice_border_n", -7.30, 9.64, 0.02, 2.74, 0.05, 0.02, "0.94 0.78 0.14 1", decor=True))
    decor.append(_box("ice_border_s", -7.30, 5.36, 0.02, 2.74, 0.05, 0.02, "0.94 0.78 0.14 1", decor=True))

    # --- Zone 0 (Center Plaza Surround): Varied-Height 4-18 cm Stepping Boxes around Spawn Pad ---
    # Replaces the flat checkered apron (|x|, |y| <= 2.75 m, r >= 1.35 m) with immediate parkour boxes!
    for ix in range(12):
        for iy in range(12):
            xc = -2.75 + ix * 0.50
            yc = -2.75 + iy * 0.50
            if math.hypot(xc, yc) < 1.35:
                continue
            bh = float(rng.uniform(0.04, 0.18))
            t_col = (bh - 0.04) / 0.14
            r_c = 0.50 + 0.24 * t_col
            g_c = 0.48 + 0.18 * t_col
            b_c = 0.44 + 0.10 * t_col
            phys.append(_box(f"plaza_box_{ix}_{iy}", xc, yc, bh / 2.0, 0.24, 0.24, bh / 2.0, f"{r_c:.2f} {g_c:.2f} {b_c:.2f} 1"))

    # --- Decorative Campus Planters & Trees (trunks physical, foliage high up in decor_props) ---
    for i, (fx, fy) in enumerate([(3.35, 3.35), (-3.35, 3.35), (3.35, -3.55), (-3.35, -3.55)]):
        phys.append(_box(f"planter_{i}", fx, fy, 0.18, 0.46, 0.46, 0.18, "0.66 0.34 0.24 1"))
        decor.append(_box(f"shrub_{i}", fx, fy, 0.42, 0.36, 0.36, 0.12, "0.22 0.56 0.24 1", decor=True))

    for i, (tx, ty) in enumerate([(-11.4, 9.8), (-11.4, 5.2), (11.2, 9.8), (11.2, 3.0), (-11.4, -4.6), (11.2, -5.6)]):
        phys.append(_box(f"trunk_{i}", tx, ty, 0.70, 0.14, 0.14, 0.70, "0.42 0.28 0.16 1"))
        decor.append(f'      <geom name="canopy_{i}" type="sphere" pos="{tx:.2f} {ty:.2f} 1.95" size="0.82" rgba="0.20 0.52 0.24 0.96" contype="0" conaffinity="0"/>')

    xml_path = os.path.join(assets_dir, "scene_realistic_park.xml")
    xml = f"""<mujoco model="go2_realistic_park">
  <include file="go2.xml"/>
  <statistic center="0 0 0.6" extent="14.0"/>
  <visual>
    <headlight diffuse="0.48 0.48 0.48" ambient="0.24 0.24 0.24" specular="0.06 0.06 0.06"/>
    <rgba haze="0.16 0.26 0.38 1"/>
    <global azimuth="130" elevation="-26" offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.40 0.64 0.88" rgb2="0.08 0.14 0.22" width="512" height="3072"/>
    <texture type="2d" name="park_tex" file="assets/realistic_park_tex.png"/>
    <material name="park_mat" texture="park_tex" texuniform="false" reflectance="0.0" specular="0.05"/>
    <hfield name="park_hf" file="realistic_park_hf.png" size="{R:.2f} {R:.2f} {Z_MAX:.6f} 0.10"/>
  </asset>
  <worldbody>
    <light pos="6 -4 14" dir="-0.25 0.20 -1" diffuse="0.45 0.45 0.43" specular="0.10 0.10 0.10" directional="true" castshadow="false"/>
    <geom name="park_terrain" type="hfield" hfield="park_hf" pos="0 0 0" material="park_mat" friction="1.0 0.005 0.0001"/>
{chr(10).join(phys)}
    <body name="decor_props" pos="0 0 0">
{chr(10).join(decor)}
    </body>
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)
    return xml_path, H_exact, R, Z_MAX
