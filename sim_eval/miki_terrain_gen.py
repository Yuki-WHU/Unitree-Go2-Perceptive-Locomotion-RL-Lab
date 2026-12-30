"""Miki et al. (Science Robotics 2022) Procedural Outdoor Terrain Generator for MuJoCo.

Builds a rich 24m x 24m open-world arena combining:
  - Continuous multi-octave heightfield (<hfield>) with exact RGB terrain texture:
      * NW (+X, +Y): Organic rocky hillside & mountain ridge (multi-octave fractal noise + boulders)
      * NE (+X, -Y): 18-deg pyramid ramp & cross-slope traverse
      * Far -X     : Rolling alpine waves & rough cobblestone washboard
  - Crisp rigid boxes (<geom type="box">) for sharp vertical edges:
      * +X (East)  : 14 cm x 30 cm continuous up & down stairs (16 steps)
      * +Y (North) : Real building steep stairs (19.5 cm + 8 x 16.0 cm, 32.2 cm tread)
      * -Y (South) : Miki discrete rubble & stepping stones (0-18 cm + gaps)
      * SW (-X,+Y) : Slippery ice board (friction=0.08, priority=2)
      * SE (-X,-Y) : 0.78 m narrow corridor + 12 cm & 16 cm standalone curbs
"""

from __future__ import annotations

import math
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def _fractal_noise(n: int, rng: np.random.Generator, sigmas=(24.0, 10.0, 4.0, 1.5), weights=(0.55, 0.28, 0.12, 0.05)) -> np.ndarray:
    acc = np.zeros((n, n), dtype=np.float64)
    for sig, w in zip(sigmas, weights):
        raw = rng.standard_normal((n, n))
        sm = gaussian_filter(raw, sigma=sig, mode="reflect")
        sm = (sm - sm.mean()) / (sm.std() + 1e-8)
        acc += w * sm
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-8)
    return acc


def build_miki_wild_scene(assets_dir: str, seed: int = 42) -> tuple[str, np.ndarray, float, float]:
    """Generate `scene_miki_wild.xml`, `miki_wild_hf.png`, and `miki_wild_tex.png`.

    Returns:
        (xml_path, h_grid_meters, half_extent_xy, z_max)
        where h_grid_meters[iy, ix] is the exact height in meters at:
          wx = -half_extent + ix * (2*half_extent / (N-1))
          wy = -half_extent + iy * (2*half_extent / (N-1))
    """
    rng = np.random.default_rng(seed)
    N = 481  # 5 cm resolution over 24m x 24m
    R = 12.0
    Z_MAX = 1.20

    xs = np.linspace(-R, R, N)
    ys = np.linspace(-R, R, N)
    XX, YY = np.meshgrid(xs, ys)  # shape (N, N): axis 0 = y (-R..+R), axis 1 = x (-R..+R)

    H = np.zeros((N, N), dtype=np.float64)
    # Zone masks for clean blending and RGB coloring
    def smooth_box(x0, x1, y0, y1, margin=0.8):
        mx = np.clip((XX - x0) / margin, 0.0, 1.0) * np.clip((x1 - XX) / margin, 0.0, 1.0)
        my = np.clip((YY - y0) / margin, 0.0, 1.0) * np.clip((y1 - YY) / margin, 0.0, 1.0)
        m = mx * my
        return m * m * (3.0 - 2.0 * m)

    # 1. NW (+X, +Y): Organic rocky hillside + multi-octave mountain boulders (x in [2.2, 11.2], y in [2.2, 11.2])
    m_hills = smooth_box(2.2, 11.2, 2.2, 11.2, margin=1.0)
    f_big = _fractal_noise(N, rng, sigmas=(26.0, 11.0, 4.5, 1.3), weights=(0.55, 0.25, 0.14, 0.06))
    # Smooth hill dome + rocky roughness
    dome = np.exp(-(((XX - 6.8) / 3.4) ** 2 + ((YY - 6.8) / 3.4) ** 2))
    hill_h = 0.65 * dome + 0.35 * f_big
    # Add discrete rocky bumps (Miki rough stones)
    rocks = np.zeros((N, N), dtype=np.float64)
    for _ in range(90):
        rx = rng.uniform(2.6, 10.6)
        ry = rng.uniform(2.6, 10.6)
        rr = rng.uniform(0.12, 0.32)
        rh = rng.uniform(0.03, 0.11)
        rocks = np.maximum(rocks, rh * np.exp(-(((XX - rx) ** 2 + (YY - ry) ** 2) / (rr * rr))))
    H += m_hills * (hill_h + rocks)

    # 2. NE (+X, -Y): 18-deg Pyramid Ramp & Cross-Slope (x in [2.5, 10.5], y in [-10.5, -2.5])
    m_ramp = smooth_box(2.5, 10.5, -10.5, -2.5, margin=0.6)
    dx_r = np.abs(XX - 6.5)
    dy_r = np.abs(YY - (-6.5))
    pyr = np.maximum(0.0, 1.0 - np.maximum(dx_r, dy_r) / 3.6) * 0.95  # ~15-18 deg slope, 0.95m peak with flat top
    pyr = np.minimum(pyr, 0.72)  # flat summit plateau!
    rough_r = (_fractal_noise(N, rng, sigmas=(3.0, 1.2), weights=(0.6, 0.4)) - 0.5) * 0.03
    H += m_ramp * np.maximum(0.0, pyr + rough_r)

    # 3. Far -X (West): Rolling Alpine Waves + Cobblestone Washboard (x in [-10.8, -4.2], y in [-4.5, 4.5])
    m_wave = smooth_box(-10.8, -4.2, -4.5, 4.5, margin=0.9)
    wave = 0.16 * (0.5 + 0.5 * np.sin(2.0 * math.pi * XX / 2.2) * np.cos(2.0 * math.pi * YY / 2.8))
    cobble = _fractal_noise(N, rng, sigmas=(2.2, 0.9), weights=(0.55, 0.45)) * 0.055
    H += m_wave * (wave + cobble)

    # Keep central spawn plaza + rigid box zones strictly flat (z = 0) so stairs/boxes sit flush!
    keep_flat = (
        smooth_box(-2.2, 2.2, -2.2, 2.2, margin=0.35)      # center plaza
        + smooth_box(1.2, 10.2, -1.8, 1.8, margin=0.35)    # +X 14cm stairs
        + smooth_box(-1.8, 1.8, 1.8, 10.5, margin=0.35)    # +Y real stairs
        + smooth_box(-2.2, 2.2, -9.8, -1.8, margin=0.35)   # -Y rubble/stepping stones
        + smooth_box(-9.0, -2.0, 2.0, 8.5, margin=0.35)    # SW ice board
        + smooth_box(-9.0, -2.0, -8.5, -2.0, margin=0.35)  # SE narrow corridor + curbs
    )
    H *= np.clip(1.0 - keep_flat, 0.0, 1.0)
    H = np.clip(H, 0.0, Z_MAX)
    # MuJoCo auto-normalizes PNG hfields to [0, 1] using (pix - min)/(max - min) * size[2].
    # Setting Z_MAX = H.max() guarantees min(h_u8)=0 and max(h_u8)=255 so physics == H_exact to 0.000 mm!
    Z_MAX = max(float(H.max()), 0.10)

    # MuJoCo reads PNG with row 0 = +Y (top), so flip axis 0 when saving PNG!
    h_u8 = np.clip(np.round((H / Z_MAX) * 255.0), 0, 255).astype(np.uint8)
    H_exact = (h_u8.astype(np.float64) / 255.0) * Z_MAX

    png_dir = os.path.join(assets_dir, "assets")
    os.makedirs(png_dir, exist_ok=True)
    hf_png = os.path.join(png_dir, "miki_wild_hf.png")
    Image.fromarray(np.flipud(h_u8), mode="L").save(hf_png)

    # Build rich procedural RGB terrain texture (earthy rock on hills, slate on ramps, subtle grid on flat)
    tex = np.zeros((N, N, 3), dtype=np.float64)
    # Base flat ground: clean dark slate checker
    chk = ((np.floor(XX) + np.floor(YY)) % 2 == 0).astype(np.float64)
    tex[:, :, 0] = 56 + 14 * chk
    tex[:, :, 1] = 66 + 14 * chk
    tex[:, :, 2] = 76 + 14 * chk

    # Rocky hillside: alpine granite gray-brown with elevation shading
    h_frac = np.clip(H_exact / 0.85, 0.0, 1.0)
    rock_r = 95 + 65 * h_frac + 25 * f_big
    rock_g = 90 + 55 * h_frac + 20 * f_big
    rock_b = 78 + 45 * h_frac + 15 * f_big
    for c, rc in enumerate((rock_r, rock_g, rock_b)):
        tex[:, :, c] = tex[:, :, c] * (1.0 - m_hills) + rc * m_hills

    # Pyramid ramp: warm sandstone / alpine dirt
    for c, base_c in enumerate((135, 118, 92)):
        tex[:, :, c] = tex[:, :, c] * (1.0 - m_ramp) + (base_c + 45 * h_frac) * m_ramp

    # Alpine waves: mossy highland green-brown
    for c, base_c in enumerate((82, 102, 74)):
        tex[:, :, c] = tex[:, :, c] * (1.0 - m_wave) + (base_c + 40 * h_frac) * m_wave

    tex_u8 = np.clip(tex, 0, 255).astype(np.uint8)
    tex_png = os.path.join(png_dir, "miki_wild_tex.png")
    Image.fromarray(np.flipud(tex_u8), mode="RGB").save(tex_png)

    # Build rigid box obstacles
    geoms = []
    # Zone 1 (+X): 14 cm x 30 cm Up & Down Stairs
    for k in range(8):
        h = (k + 1) * 0.14
        xc = 2.0 + (k + 0.5) * 0.30
        rgba = "0.84 0.86 0.90 1" if k % 2 == 0 else "0.34 0.46 0.60 1"
        geoms.append(f'    <geom name="s14_u{k}" type="box" pos="{xc:.3f} 0 {h/2:.4f}" size="0.15 1.35 {h/2:.4f}" rgba="{rgba}" friction="1.0 0.005 0.0001"/>')
    h_t14 = 8 * 0.14
    geoms.append(f'    <geom name="s14_top" type="box" pos="{2.0 + 8*0.30 + 0.70:.3f} 0 {h_t14/2:.4f}" size="0.70 1.35 {h_t14/2:.4f}" rgba="0.54 0.62 0.54 1" friction="1.0 0.005 0.0001"/>')
    for k in range(8):
        h = (7 - k) * 0.14
        if h <= 0.001:
            continue
        xc = 2.0 + 8 * 0.30 + 1.40 + (k + 0.5) * 0.30
        rgba = "0.84 0.86 0.90 1" if k % 2 == 0 else "0.34 0.46 0.60 1"
        geoms.append(f'    <geom name="s14_d{k}" type="box" pos="{xc:.3f} 0 {h/2:.4f}" size="0.15 1.35 {h/2:.4f}" rgba="{rgba}" friction="1.0 0.005 0.0001"/>')

    # Zone 2 (+Y): Real Building Steep Stairs (19.5 cm + 8 x 16.0 cm)
    for k in range(9):
        h = 0.195 + 0.16 * k
        yc = 2.4 + (k + 0.5) * 0.322
        rgba = "0.90 0.82 0.74 1" if k % 2 == 0 else "0.60 0.44 0.34 1"
        geoms.append(f'    <geom name="sr_{k}" type="box" pos="0 {yc:.3f} {h/2:.4f}" size="1.35 0.161 {h/2:.4f}" rgba="{rgba}" friction="1.0 0.005 0.0001"/>')
    h_tr = 0.195 + 0.16 * 8
    geoms.append(f'    <geom name="sr_top" type="box" pos="0 {2.4 + 9*0.322 + 0.85:.3f} {h_tr/2:.4f}" size="1.35 0.85 {h_tr/2:.4f}" rgba="0.54 0.62 0.54 1" friction="1.0 0.005 0.0001"/>')

    # Zone 3 (-Y): Miki Discrete Rubble & Stepping Blocks (0-18 cm)
    grid = 0.38
    for ix in range(9):
        for iy in range(10):
            h = float(rng.uniform(0.02, 0.18))
            xc = (ix - 4) * grid
            yc = -2.4 - (iy + 0.5) * grid
            sh = 0.40 + 0.38 * (h / 0.18)
            geoms.append(f'    <geom name="rub_{ix}_{iy}" type="box" pos="{xc:.3f} {yc:.3f} {h/2:.4f}" size="{grid/2:.3f} {grid/2:.3f} {h/2:.4f}" rgba="{sh:.2f} {sh:.2f} {sh+0.05:.2f} 1" friction="1.0 0.005 0.0001"/>')

    # Zone 4 (SW: -X, +Y): Slippery Ice Board (friction=0.08, priority=2!)
    geoms.append('    <geom name="ice_board" type="box" pos="-5.2 5.0 0.015" size="2.4 1.8 0.015" rgba="0.65 0.88 0.98 0.92" friction="0.08 0.002 0.0001" priority="2"/>')

    # Zone 5 (SE: -X, -Y): Narrow Corridor (0.80 m wide) + Standalone 12 cm & 16 cm Curbs
    geoms.append('    <geom name="corr_wall_l" type="box" pos="-5.2 -3.9 0.45" size="2.2 0.08 0.45" rgba="0.52 0.54 0.58 1" friction="0.8 0.005 0.0001"/>')
    geoms.append('    <geom name="corr_wall_r" type="box" pos="-5.2 -4.86 0.45" size="2.2 0.08 0.45" rgba="0.52 0.54 0.58 1" friction="0.8 0.005 0.0001"/>')
    geoms.append('    <geom name="curb_12" type="box" pos="-4.0 -6.4 0.06" size="0.50 0.50 0.06" rgba="0.35 0.68 0.46 1" friction="1.0 0.005 0.0001"/>')
    geoms.append('    <geom name="curb_16" type="box" pos="-5.6 -6.4 0.08" size="0.50 0.50 0.08" rgba="0.78 0.46 0.34 1" friction="1.0 0.005 0.0001"/>')

    xml_path = os.path.join(assets_dir, "scene_miki_wild.xml")
    xml = f"""<mujoco model="go2_miki_wild">
  <include file="go2.xml"/>
  <statistic center="0 0 0.4" extent="4.0"/>
  <visual>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.32 0.32 0.32" specular="0.1 0.1 0.1"/>
    <rgba haze="0.18 0.28 0.40 1"/>
    <global azimuth="130" elevation="-24"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.38 0.58 0.80" rgb2="0.06 0.10 0.16" width="512" height="3072"/>
    <texture type="2d" name="wild_tex" file="assets/miki_wild_tex.png"/>
    <material name="wild_mat" texture="wild_tex" texuniform="false" reflectance="0.08" specular="0.1"/>
    <hfield name="wild_hf" file="miki_wild_hf.png" size="{R:.2f} {R:.2f} {Z_MAX:.6f} 0.10"/>
  </asset>
  <worldbody>
    <light pos="4 4 10" dir="-0.3 -0.3 -1" directional="true"/>
    <geom name="wild_terrain" type="hfield" hfield="wild_hf" pos="0 0 0" material="wild_mat" friction="1.0 0.005 0.0001"/>
{chr(10).join(geoms)}
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)
    return xml_path, H_exact, R, Z_MAX
