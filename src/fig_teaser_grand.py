#!/usr/bin/env python3
"""Render Figure 1: IJCV double-column teaser with 3D rendered problem visualization (160 mm).

Layout (5 panels a-e, restrained light academic palette, strictly orthogonal connectors):
  Top row:
    (a) 3D Perspective Render of Aerial Ego-Motion Coupling & Lever-Arm Uncertainty:
        hovering quadrotor UAV, dual camera frustums (frame t-1 vs shifted frame t),
        3D shaded ground vehicles + pavement grid, displaced track prior hitting adjacent
        car, static inlier centroid pivot p_bar, and radial calibrated UC-CMC uncertainty gates.
    (b) Real VisDrone2019-MOT f138 (No CMC): 15.8 px shift drives every prior onto a
        neighboring car, producing 17 ID switches in one frame.
    (c) Real VisDrone2019-MOT f138 (Virtual Tripod + UC-CMC): Frobenius exact-similarity
        alignment + UC-CMC restores zero-switch tracking (0 IDSW, all identities kept).
  Bottom row:
    (d) Shared Failure Mechanism Across Benchmarks (30x-38x IDSW surge vs relative dose).
    (e) Nine-Fold Exposure Gap Explains VisDrone vs. UAVDT Benchmark Divergence.

Output: paper/figs/fig_teaser_unified.png (600 DPI)
"""
from __future__ import annotations

import json
import math
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch
import numpy as np
from PIL import Image, ImageDraw

import ijcv_style as S

DATA = S.DATA
VIS = S.VIS
OUT = S.OUT / "fig_teaser_unified.png"

NAVY   = "#1B365D"
BLUE   = "#1D5FA7"
TEAL   = "#0F766E"
RED    = "#C0392B"
INK    = "#1E293B"
INK2   = "#475569"
BORDER = "#94A3B8"
SOFT   = "#F1F5F9"


def add_straight_arrow(ax, x1, y1, x2, y2, lw=1.15, color=NAVY, ls="-", ms=6.2, style="-|>", z=10):
    """Strictly horizontal or vertical arrow."""
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"{style},head_length={ms*0.62},head_width={ms*0.34}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0.5, shrinkB=0.5,
    )
    ax.add_patch(a)
    return a


def add_ortho_leader(ax, pts, lw=0.80, color=NAVY, ls="-", ms=4.5, z=12):
    """Strictly horizontal/vertical 90-degree polyline ending with a crisp arrowhead."""
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, lw=lw, ls=ls, solid_joinstyle="miter", zorder=z)
    a = FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle=f"-|>,head_length={ms*0.58},head_width={ms*0.32}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0.0, shrinkB=0.5,
    )
    ax.add_patch(a)
    return a


def render_3d_uav_problem_image(W_px: int = 1584, H_px: int = 1100) -> tuple[np.ndarray, dict]:
    """Software 3D perspective renderer (Z-sorted lit meshes + frustum projection) of the
    aerial platform-motion coupling problem and radial lever-arm gate geometry.
    Returns (RGB uint8 image, 2D pixel anchor dictionary for crisp vector annotations).
    """
    # Render on sky/pearl gradient backdrop matching IJCV palette
    y_grad = np.linspace(0.0, 1.0, H_px, dtype=np.float32)[:, None, None]
    sky_top = np.array([232, 241, 250], dtype=np.float32)  # #E8F1FA
    sky_bot = np.array([248, 251, 255], dtype=np.float32)  # #F8FBFF
    bg_arr = np.clip((1.0 - y_grad) * sky_top + y_grad * sky_bot, 0, 255).astype(np.uint8)
    bg_arr = np.broadcast_to(bg_arr, (H_px, W_px, 3)).copy()
    pil = Image.fromarray(bg_arr, mode="RGB").convert("RGBA")

    # Viewer camera extrinsics (balanced 1.44 aspect framing with generous top/bottom label margins)
    cam_pos = np.array([-14.8, -18.2, 11.4], dtype=float)
    look_at = np.array([0.85, 0.65, 2.55], dtype=float)
    fwd = look_at - cam_pos
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R_cam = np.stack([right, -up, fwd], axis=0)  # +x right, +y down, +z forward
    f_len = W_px * 1.02
    cx, cy = W_px * 0.495, H_px * 0.515

    def project(pts3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = (np.atleast_2d(pts3) - cam_pos) @ R_cam.T
        z = np.maximum(p[:, 2], 0.2)
        u = f_len * (p[:, 0] / z) + cx
        v = f_len * (p[:, 1] / z) + cy
        return np.stack([u, v], axis=-1), z

    light_dir = np.array([-0.45, -0.52, 0.72])
    light_dir /= np.linalg.norm(light_dir)

    faces: list[tuple[float, list[tuple[float, float]], tuple[int, int, int, int], tuple[int, int, int, int] | None]] = []

    def add_poly(pts3: np.ndarray, base_rgb: tuple[int, int, int], alpha: int = 255,
                 edge_rgba: tuple[int, int, int, int] | None = None, bias: float = 0.0, shade: bool = True):
        pts3 = np.asarray(pts3, float)
        uv, z = project(pts3)
        if shade and len(pts3) >= 3:
            n = np.cross(pts3[1] - pts3[0], pts3[2] - pts3[0])
            nn = np.linalg.norm(n)
            if nn > 1e-8:
                n /= nn
                # Flip toward viewer so double-sided light reflects cleanly
                view_vec = cam_pos - pts3.mean(0)
                if np.dot(n, view_vec) < 0:
                    n = -n
                lam = max(0.0, float(np.dot(n, light_dir)))
                k = 0.62 + 0.42 * lam
            else:
                k = 0.85
        else:
            k = 1.0
        col = (
            int(np.clip(base_rgb[0] * k, 0, 255)),
            int(np.clip(base_rgb[1] * k, 0, 255)),
            int(np.clip(base_rgb[2] * k, 0, 255)),
            int(alpha),
        )
        faces.append((float(z.mean()) + bias, [(float(x), float(y)) for x, y in uv], col, edge_rgba))

    def add_box(c_xyz, lwh, rgb, yaw=0.0, roll=0.0, pitch=0.0, alpha=255, edge=None, bias=0.0, shade=True):
        dx, dy, dz = [v * 0.5 for v in lwh]
        corners = np.array([
            [-dx, -dy, -dz], [dx, -dy, -dz], [dx, dy, -dz], [-dx, dy, -dz],
            [-dx, -dy,  dz], [dx, -dy,  dz], [dx, dy,  dz], [-dx, dy,  dz],
        ], float)
        cz, sz = math.cos(yaw), math.sin(yaw)
        cy_, sy_ = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        R = Rz @ Ry @ Rx
        wpts = corners @ R.T + np.asarray(c_xyz, float)
        quads = [
            [0, 3, 2, 1],  # bottom
            [4, 5, 6, 7],  # top
            [0, 1, 5, 4],  # front-y
            [2, 3, 7, 6],  # back+y
            [1, 2, 6, 5],  # +x
            [3, 0, 4, 7],  # -x
        ]
        for q in quads:
            add_poly(wpts[q], rgb, alpha=alpha, edge_rgba=edge, bias=bias, shade=shade)

    def add_car(cx_w: float, cy_w: float, body_rgb: tuple[int, int, int], yaw: float = 0.0, scale: float = 1.0):
        # Soft contact shadow on z = 0.01
        add_box((cx_w + 0.14, cy_w + 0.12, 0.015), (2.35 * scale, 1.15 * scale, 0.02),
                (145, 162, 182), yaw=yaw, alpha=145, edge=None, bias=0.10, shade=False)
        # Main lower chassis
        add_box((cx_w, cy_w, 0.28 * scale), (2.05 * scale, 0.96 * scale, 0.44 * scale),
                body_rgb, yaw=yaw, edge=(45, 65, 92, 150), bias=0.0)
        # Upper cabin (slightly lighter tinted glass + roof)
        roof_rgb = tuple(min(255, int(c * 1.08 + 20)) for c in body_rgb)
        add_box((cx_w - 0.10 * scale * math.cos(yaw), cy_w - 0.10 * scale * math.sin(yaw), 0.62 * scale),
                (1.12 * scale, 0.80 * scale, 0.28 * scale),
                roof_rgb, yaw=yaw, edge=(50, 72, 100, 175), bias=-0.02)

    # 1. Ground road platform (light architectural paving slab + subtle beveled curb)
    add_box((0.5, 0.2, -0.18), (18.5, 12.6, 0.34), (222, 232, 243), edge=(155, 176, 198, 220), bias=5.0, shade=False)
    add_poly([[-8.6, -5.9, 0.0], [9.6, -5.9, 0.0], [9.6, 6.3, 0.0], [-8.6, 6.3, 0.0]],
             (239, 244, 250), alpha=255, edge_rgba=(160, 178, 198, 210), bias=4.8, shade=False)

    # Road asphalt band & subtle dashed lane stripes
    add_poly([[-8.3, -2.55, 0.005], [9.3, -2.55, 0.005], [9.3, 3.35, 0.005], [-8.3, 3.35, 0.005]],
             (203, 214, 228), alpha=255, edge_rgba=(148, 165, 186, 180), bias=4.5, shade=False)
    for sx in np.linspace(-7.4, 8.2, 8):
        add_poly([[sx, 0.32, 0.008], [sx + 1.05, 0.32, 0.008], [sx + 1.05, 0.48, 0.008], [sx, 0.48, 0.008]],
                 (248, 251, 255), alpha=230, bias=4.4, shade=False)

    # Architectural curb / sidewalk grid lines + static inlier features (+) on pavement
    for gx in np.linspace(-7.0, 8.0, 6):
        add_poly([[gx, -5.6, 0.003], [gx + 0.04, -5.6, 0.003], [gx + 0.04, 6.0, 0.003], [gx, 6.0, 0.003]],
                 (214, 224, 236), alpha=200, bias=4.6, shade=False)

    # Ground-plane camera FOV footprints:
    # Frame t-1 footprint (slate dashed reference): centered near (-0.8, 0.2)
    f0_pts = np.array([[-5.9, -4.3, 0.014], [4.5, -4.3, 0.014], [4.5, 4.7, 0.014], [-5.9, 4.7, 0.014]])
    # Frame t shifted+rolled footprint (after yaw/roll): shifted +rotated over road
    th_fov = math.radians(-11.0)
    sh_fov = np.array([2.25, 0.55, 0.0])
    c_t, s_t = math.cos(th_fov), math.sin(th_fov)
    R_fov = np.array([[c_t, -s_t, 0], [s_t, c_t, 0], [0, 0, 1]])
    f1_pts = (f0_pts - f0_pts.mean(0)) @ R_fov.T + f0_pts.mean(0) + sh_fov
    f1_pts[:, 2] = 0.018

    # Translucent fill for shifted camera FOV footprint on pavement
    add_poly(f1_pts, (29, 95, 167), alpha=32, edge_rgba=(29, 95, 167, 210), bias=3.9, shade=False)

    # 3D Vehicles parked / moving cleanly along the road (selected so projections stay super crisp!)
    # Car A (central pair left): steel-blue sedan
    add_car(-2.35, -1.05, (92, 134, 178), yaw=0.04, scale=1.02)
    # Car B (adjacent neighbor shifted onto by uncompensated prior!): crimson-brick accent car
    add_car(-0.05, -0.85, (192, 74, 62), yaw=0.03, scale=1.02)
    # Car C (second lane): calm slate sedan
    add_car(-1.45, 1.85, (112, 140, 172), yaw=-0.02, scale=0.98)
    # Car D (peripheral corner car illustrating wider calibrated UC-CMC lever-arm gate!): teal-navy SUV
    add_car(4.85, 2.15, (48, 128, 140), yaw=-0.05, scale=1.08)

    # 2. Hovering 3D Quadrotor UAV (with bank & roll tilt) comfortably inside upper sky zone
    uav_c0 = np.array([-1.05, 0.15, 6.75])
    uav_c1 = np.array([1.25, 0.55, 6.75])
    uav_yaw, uav_roll, uav_pitch = math.radians(-14.0), math.radians(11.5), math.radians(-6.0)
    # Body fuselage + gimbal camera pod
    add_box(uav_c1, (1.55, 0.85, 0.38), (44, 72, 110), yaw=uav_yaw, roll=uav_roll, pitch=uav_pitch,
            edge=(20, 36, 62, 235), bias=-2.0)
    add_box(uav_c1 + np.array([0.05, 0.0, -0.34]), (0.58, 0.52, 0.36), (29, 95, 167),
            yaw=uav_yaw, roll=uav_roll, pitch=uav_pitch, edge=(18, 42, 78, 240), bias=-2.1)
    # 4 quadrotor arms + motors
    cz, sz = math.cos(uav_yaw), math.sin(uav_yaw)
    cy_, sy_ = math.cos(uav_pitch), math.sin(uav_pitch)
    cr, sr = math.cos(uav_roll), math.sin(uav_roll)
    Ruav = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    rotor_offsets = []
    for sx_a, sy_a in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        arm_local = np.array([sx_a * 0.92, sy_a * 0.88, 0.05])
        arm_world = uav_c1 + Ruav @ (arm_local * 0.58)
        arm_yaw = uav_yaw + math.atan2(sy_a, sx_a)
        add_box(arm_world, (1.18, 0.16, 0.12), (55, 84, 122), yaw=arm_yaw, roll=uav_roll * 0.5, pitch=uav_pitch * 0.5,
                edge=(25, 45, 75, 220), bias=-1.9)
        mot = uav_c1 + Ruav @ (arm_local * 1.02)
        add_box(mot + np.array([0, 0, 0.10]), (0.28, 0.28, 0.20), (30, 48, 76), yaw=uav_yaw, roll=uav_roll, pitch=uav_pitch, bias=-2.2)
        rotor_offsets.append(mot + np.array([0, 0, 0.22]))

    # 3. Depth-sort opaque & translucent faces back-to-front (largest z first)
    faces.sort(key=lambda item: -item[0])

    layer = Image.new("RGBA", (W_px, H_px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    for _z, poly, fill_rgba, edge_rgba in faces:
        draw.polygon(poly, fill=fill_rgba, outline=edge_rgba)
    pil = Image.alpha_composite(pil, layer)

    # 4. Vector frustum pyramids, rotor spin discs, displaced box projection & radial lever-arm gates
    ov = Image.new("RGBA", (W_px, H_px), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")

    # Translucent rotor discs (soft steel blue elliptical rings around motor tops)
    for rc in rotor_offsets:
        ang = np.linspace(0, 2 * math.pi, 28)
        ring_local = np.stack([0.82 * np.cos(ang), 0.82 * np.sin(ang), np.zeros_like(ang)], axis=1)
        ring_world = rc[None, :] + ring_local @ Ruav.T
        ruv, _ = project(ring_world)
        rpts = [(float(x), float(y)) for x, y in ruv]
        od.polygon(rpts, fill=(148, 189, 228, 65), outline=(45, 92, 145, 195))

    # Frustum rays from Frame t-1 (dashed muted slate) and Frame t (solid crisp blue)
    cam_t0_uv, _ = project(uav_c0 + np.array([0.0, 0.0, -0.35]))
    cam_t1_uv, _ = project(uav_c1 + np.array([0.0, 0.0, -0.38]))
    f0_uv, _ = project(f0_pts)
    f1_uv, _ = project(f1_pts)

    def draw_dashed_line(p0, p1, rgba, width=2, dash=12, gap=8):
        x0, y0 = p0; x1, y1 = p1
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1:
            return
        steps = int(dist / (dash + gap)) + 1
        ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
        for i in range(steps):
            s = i * (dash + gap)
            e = min(dist, s + dash)
            if e > s:
                od.line([(x0 + ux * s, y0 + uy * s), (x0 + ux * e, y0 + uy * e)], fill=rgba, width=width)

    # Draw previous frustum footprint & edges (subtle dashed grey-slate)
    for k in range(4):
        draw_dashed_line(f0_uv[k], f0_uv[(k + 1) % 4], (100, 116, 139, 175), width=2, dash=14, gap=10)
        draw_dashed_line(cam_t0_uv[0], f0_uv[k], (115, 132, 152, 145), width=2, dash=10, gap=10)

    # Previous UAV silhouette ghost marker
    od.ellipse([cam_t0_uv[0][0] - 11, cam_t0_uv[0][1] - 7, cam_t0_uv[0][0] + 11, cam_t0_uv[0][1] + 7],
               fill=(148, 163, 184, 150), outline=(71, 85, 105, 220), width=2)

    # Current frustum translucent side ray veil + sharp blue wireframe
    for k in range(4):
        tri = [(float(cam_t1_uv[0][0]), float(cam_t1_uv[0][1])),
               (float(f1_uv[k][0]), float(f1_uv[k][1])),
               (float(f1_uv[(k + 1) % 4][0]), float(f1_uv[(k + 1) % 4][1]))]
        od.polygon(tri, fill=(29, 95, 167, 16))
    for k in range(4):
        od.line([(float(cam_t1_uv[0][0]), float(cam_t1_uv[0][1])),
                 (float(f1_uv[k][0]), float(f1_uv[k][1]))], fill=(29, 95, 167, 175), width=2)
        od.line([(float(f1_uv[k][0]), float(f1_uv[k][1])),
                 (float(f1_uv[(k + 1) % 4][0]), float(f1_uv[(k + 1) % 4][1]))], fill=(29, 95, 167, 235), width=3)

    # Static inliers on pavement ('+' markers) and Inlier Centroid pivot p_bar
    inlier_w = np.array([
        [-4.2, -3.5, 0.02], [-2.8, 3.8, 0.02], [-0.5, -4.1, 0.02], [1.8, 4.3, 0.02],
        [3.6, -3.7, 0.02], [6.2, -3.2, 0.02], [-5.2, 2.2, 0.02], [2.4, -4.4, 0.02],
    ])
    inl_uv, _ = project(inlier_w)
    for px_i, py_i in inl_uv:
        od.line([(px_i - 8, py_i), (px_i + 8, py_i)], fill=(71, 85, 105, 220), width=2)
        od.line([(px_i, py_i - 8), (px_i, py_i + 8)], fill=(71, 85, 105, 220), width=2)

    pbar_w = np.array([[-0.35, 0.45, 0.022]])
    pbar_uv, _ = project(pbar_w)
    pbx, pby = float(pbar_uv[0][0]), float(pbar_uv[0][1])
    od.rectangle([pbx - 9, pby - 9, pbx + 9, pby + 9], fill=(27, 54, 93, 255), outline=(255, 255, 255, 255), width=2)

    # Prior drift box: uncompensated track prior from Car A landing right over Car B!
    carB_gt = np.array([[-1.20, -1.52, 0.025], [1.10, -1.52, 0.025], [1.10, -0.18, 0.025], [-1.20, -0.18, 0.025]])
    cb_uv, _ = project(carB_gt)
    cb_pts = [(float(x), float(y)) for x, y in cb_uv]
    od.polygon(cb_pts, fill=(192, 57, 43, 38))
    for k in range(4):
        draw_dashed_line(cb_pts[k], cb_pts[(k + 1) % 4], (192, 57, 43, 240), width=3, dash=11, gap=6)

    # Radial lever-arm radius line on pavement from centroid p_bar to peripheral Car D + tight vs wide gate rings
    carC_c = np.array([[-1.45, 1.85, 0.024]])
    carD_c = np.array([[4.85, 2.15, 0.024]])
    cC_uv, _ = project(carC_c)
    cD_uv, _ = project(carD_c)
    od.line([(pbx, pby), (float(cD_uv[0][0]), float(cD_uv[0][1]))], fill=(15, 118, 110, 210), width=3)

    # Peripheral Car D wide calibrated UC-CMC gate footprint vs tight center Car C footprint
    gate_C = np.array([[-2.55, 1.25, 0.025], [-0.35, 1.25, 0.025], [-0.35, 2.45, 0.025], [-2.55, 2.45, 0.025]])
    gate_D = np.array([[3.15, 1.05, 0.025], [6.55, 1.05, 0.025], [6.55, 3.25, 0.025], [3.15, 3.25, 0.025]])
    for gpts, fill_c, dash_c in [
        (gate_C, (15, 118, 110, 28), (15, 118, 110, 235)),
        (gate_D, (15, 118, 110, 42), (15, 118, 110, 245)),
    ]:
        guv, _ = project(gpts)
        g2 = [(float(x), float(y)) for x, y in guv]
        od.polygon(g2, fill=fill_c)
        for k in range(4):
            draw_dashed_line(g2[k], g2[(k + 1) % 4], dash_c, width=3, dash=10, gap=6)

    pil = Image.alpha_composite(pil, ov).convert("RGB")
    img_np = np.asarray(pil)

    anchors = {
        "W": W_px, "H": H_px,
        "uav_prev": tuple(cam_t0_uv[0]),
        "uav_curr": tuple(cam_t1_uv[0]),
        "pbar": (pbx, pby),
        "carB": (float(cb_uv[:, 0].mean()), float(cb_uv[:, 1].mean())),
        "carB_top": (float(cb_uv[:, 0].mean()), float(cb_uv[:, 1].min())),
        "carC": (float(cC_uv[0][0]), float(cC_uv[0][1])),
        "carD": (float(cD_uv[0][0]), float(cD_uv[0][1])),
        "fov_edge": (float(f1_uv[2][0]), float(f1_uv[2][1])),
    }
    return img_np, anchors


def draw_real_panel(ax, im, meta, arm, show, X1, X2, Y1, Y2, title, stat_txt, stat_col, foot_txt,
                    extra_gate_px: float | None = None):
    W3 = np.asarray(meta["W_sof"], float)

    def warp_box(b, H):
        c = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1], [b[2], b[3], 1]], float) @ H.T
        c = c[:, :2] / c[:, 2:3]
        return np.r_[c.min(0), c.max(0)]

    ax.imshow(im[Y1:Y2, X1:X2])
    ax.set_xlim(0, X2 - X1)
    ax.set_ylim(Y2 - Y1, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.85)

    stroke = [pe.withStroke(linewidth=1.55, foreground="black")]
    for g in show:
        if arm == "off":
            p = np.asarray(meta["off_prev"][str(g)][1], float)
            pid0, pid1, b = meta["off_prev"][str(g)][0], meta["off_curr"][str(g)][0], np.asarray(meta["off_curr"][str(g)][1], float)
        else:
            p = warp_box(np.asarray(meta["sof_prev"][str(g)][1], float), W3)
            pid0, pid1, b = meta["sof_prev"][str(g)][0], meta["sof_curr"][str(g)][0], np.asarray(meta["sof_curr"][str(g)][1], float)

        # Prior box (white dashed)
        ax.add_patch(patches.Rectangle(
            (p[0] - X1, p[1] - Y1), p[2] - p[0], p[3] - p[1],
            fill=False, lw=0.95, ls=(0, (2.5, 1.5)), ec="white", zorder=5,
        ))
        kept = (pid0 == pid1)
        col = "#38BDF8" if kept else "#F87171"
        if extra_gate_px is not None and kept:
            gpx = extra_gate_px
            ax.add_patch(patches.Rectangle(
                (b[0] - X1 - gpx, b[1] - Y1 - gpx),
                (b[2] - b[0]) + 2 * gpx, (b[3] - b[1]) + 2 * gpx,
                fill=False, lw=0.80, ls=":", ec="#5EEAD4", zorder=6,
            ))
        ax.add_patch(patches.Rectangle(
            (b[0] - X1, b[1] - Y1), b[2] - b[0], b[3] - b[1],
            fill=False, lw=1.35, ec=col, zorder=7,
        ))
        lbl = f"#{pid1 % 1000000}" if kept else f"{pid0 % 1000000}→{pid1 % 1000000}"
        ax.text(b[0] - X1, b[3] - Y1 + 2.2, lbl,
                color="white" if kept else "#FEF08A",
                fontsize=5.5, fontweight="bold", ha="left", va="top",
                path_effects=stroke, zorder=9)

    ax.set_title(title, fontsize=6.7, fontweight="bold", color=INK, pad=4)
    ax.text(0.025, 0.96, stat_txt, transform=ax.transAxes, fontsize=5.4, fontweight="bold",
            color="white", ha="left", va="top", zorder=11,
            bbox=dict(boxstyle="square,pad=0.22", fc=stat_col, ec="none", alpha=0.92))
    ax.text(0.975, 0.04, foot_txt, transform=ax.transAxes, fontsize=5.0, fontweight="bold",
            color="white", ha="right", va="bottom", zorder=11,
            bbox=dict(boxstyle="square,pad=0.20", fc="#0F172A", ec="none", alpha=0.84))


def draw_3d_panel(ax):
    """Panel (a): 3D rendered airframe ego-motion coupling & UC-CMC lever-arm geometry."""
    im3d, anc = render_3d_uav_problem_image(1584, 1100)
    W_px, H_px = anc["W"], anc["H"]
    ax.imshow(im3d)
    ax.set_xlim(0, W_px)
    ax.set_ylim(H_px, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.85)

    # Top-left clean callout banner showing airframe motion without overlapping UAV rotors
    u0x, u0y = anc["uav_prev"]
    u1x, u1y = anc["uav_curr"]
    add_ortho_leader(ax, [(375, 112), (u1x - 135, 112), (u1x - 135, max(125, u1y - 12))], lw=0.95, color=NAVY, ms=4.8)
    ax.text(56, 74, "UAV Ego-Motion\nYaw / Roll ($\\theta_t, \\mathbf{b}_t$)",
            fontsize=4.9, fontweight="bold", color=NAVY, ha="left", va="center", linespacing=1.12,
            bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="#94A3B8", lw=0.50, alpha=0.94), zorder=14)

    # Three bottom/side orthogonal callouts spaced cleanly with zero overlap:
    # 1. Static inlier centroid pivot p_bar (left)
    pbx, pby = anc["pbar"]
    add_ortho_leader(ax, [(190, pby + 45), (pbx - 14, pby + 45), (pbx - 14, pby + 10)], lw=0.80, color=NAVY, ms=4.5)
    ax.text(44, pby + 45, "Static centroid\n$\\bar{\\mathbf{p}}$ (tight gate)", fontsize=4.6, fontweight="bold",
            color=NAVY, ha="left", va="center", linespacing=1.08,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="#94A3B8", lw=0.45, alpha=0.94), zorder=14)

    # 2. Displaced prior landing on neighbor car (center-bottom red failure)
    bx, by = anc["carB_top"]
    add_ortho_leader(ax, [(480, 945), (bx, 945), (bx, by + 62)], lw=0.80, color=RED, ms=4.5)
    ax.text(468, 978, "Prior hits neighbor\n(identity switch)", fontsize=4.55, fontweight="bold",
            color=RED, ha="center", va="center", linespacing=1.08,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec=RED, lw=0.45, alpha=0.94), zorder=14)

    # 3. Peripheral UC-CMC lever-arm gate (bottom-right teal success)
    dx_c, dy_c = anc["carD"]
    add_ortho_leader(ax, [(1265, 945), (dx_c, 945), (dx_c, dy_c + 52)], lw=0.80, color=TEAL, ms=4.5)
    ax.text(1265, 978, "Periphery: wider\ngate $\\gamma\\sqrt{v(\\mathbf{c})}$", fontsize=4.55, fontweight="bold",
            color=TEAL, ha="center", va="center", linespacing=1.08,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec=TEAL, lw=0.45, alpha=0.94), zorder=14)

    ax.set_title("3D Ego-Motion Coupling & Lever-Arm Gate", fontsize=6.7, fontweight="bold", color=INK, pad=4)


def main():
    meta = json.loads((VIS / "fig1a_meta.json").read_text(encoding="utf-8"))
    im = cv2.cvtColor(cv2.imread(str(VIS / "f2_curr.jpg")), cv2.COLOR_BGR2RGB)
    rel = json.loads((DATA / "rel_dose.json").read_text(encoding="utf-8"))

    show = meta["show"][:4]
    W3 = np.asarray(meta["W_sof"], float)

    def warp_box(b, H):
        c = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1], [b[2], b[3], 1]], float) @ H.T
        c = c[:, :2] / c[:, 2:3]
        return np.r_[c.min(0), c.max(0)]

    allb = np.array(
        [np.asarray(meta["off_prev"][str(g)][1], float) for g in show] +
        [warp_box(np.asarray(meta["sof_prev"][str(g)][1], float), W3) for g in show] +
        [np.asarray(meta["off_curr"][str(g)][1], float) for g in show] +
        [np.asarray(meta["sof_curr"][str(g)][1], float) for g in show]
    )
    x1, y1 = allb[:, :2].min(0)
    x2, y2 = allb[:, 2:].max(0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = max(x2 - x1, (y2 - y1) * 1.44) / 2.0 + 44
    X1, X2 = int(max(0, cx - half)), int(min(meta["W"], cx + half))
    hh = (X2 - X1) / 1.44 / 2.0
    Y1, Y2 = int(max(0, cy - hh)), int(min(meta["H"], cy + hh))

    # Pure white 160 mm double-column plate (clean 2-row 3D + empirical layout)
    fig = plt.figure(figsize=(6.30, 4.18), dpi=600, facecolor="white")
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    # ---- Top Row: (a) 3D Render  --->  (b) No CMC (Failure)  --->  (c) Virtual Tripod + UC-CMC (Ours) ----
    ax_a = fig.add_axes([0.015, 0.562, 0.295, 0.368], zorder=3)
    ax_b = fig.add_axes([0.354, 0.562, 0.295, 0.368], zorder=3)
    ax_c = fig.add_axes([0.692, 0.562, 0.295, 0.368], zorder=3)

    draw_3d_panel(ax_a)
    draw_real_panel(
        ax_b, im, meta, "off", show, X1, X2, Y1, Y2,
        "No CMC (VisDrone f138)", "17 IDSW in 1 frame", RED,
        "15.8 px shift | dashed: f137 prior",
    )
    draw_real_panel(
        ax_c, im, meta, "sof", show, X1, X2, Y1, Y2,
        "Virtual Tripod + UC-CMC (Ours)", "0 IDSW (all kept)", TEAL,
        "exact sim. + UC-CMC (Ours) | warped prior",
        extra_gate_px=3.0,
    )

    # Strictly horizontal arrows connecting cause -> failure -> ours
    add_straight_arrow(bg, 0.314, 0.746, 0.350, 0.746, lw=1.15, color=NAVY, ms=6.0)
    add_straight_arrow(bg, 0.653, 0.746, 0.689, 0.746, lw=1.15, color=NAVY, ms=6.0)

    # Subtle horizontal divider separating top row from bottom quantitative row
    bg.plot([0.015, 0.988], [0.514, 0.514], color="#CBD5E1", lw=0.65, zorder=2)

    # Bold Nature/IJCV lowercase panel labels
    bg.text(0.010, 0.978, "a", fontsize=9.4, fontweight="bold", color=NAVY, ha="left", va="top")
    bg.text(0.350, 0.978, "b", fontsize=9.4, fontweight="bold", color=NAVY, ha="left", va="top")
    bg.text(0.687, 0.978, "c", fontsize=9.4, fontweight="bold", color=NAVY, ha="left", va="top")

    # ---- Bottom Row: (d) Relative-dose IDSW curve | (e) 9x Exposure Gap ----
    vd = rel["sets"]["visdrone"]["bins"]["bytetrack"]
    ua = rel["sets"]["uavdt"]["bins"]["bytetrack"]
    gt_vd = np.array(vd["gt"], float)
    gt_ua = np.array(ua["gt"], float)
    x = np.arange(5)
    labels = ["<.05", ".05–.1", ".1–.25", ".25–.5", "≥.5"]

    axd = fig.add_axes([0.078, 0.105, 0.435, 0.342], zorder=3)
    axe = fig.add_axes([0.598, 0.105, 0.388, 0.342], zorder=3)
    S.style_axis(axd, "y")
    S.style_axis(axe, "y")

    axd.axvspan(1.5, 4.36, color=SOFT, alpha=0.95, zorder=0)
    axd.axvline(1.5, color=BORDER, lw=0.75, ls="--", zorder=1)
    axd.text(2.93, 136, "High relative dose ($\\tilde{d}_t \\geq 0.1$)",
             fontsize=5.6, color=NAVY, ha="center", va="top", fontweight="bold")

    series = [
        (vd["off"], RED,       "o", False, "-",  "VisDrone, no CMC"),
        (ua["off"], "#8E241C", "D", False, "--", "UAVDT, no CMC"),
        (vd["sof"], BLUE,      "o", True,  "-",  "VisDrone, + CMC (Ours)"),
        (ua["sof"], TEAL,      "D", True,  "--", "UAVDT, + CMC (Ours)"),
    ]
    for y, c, m, filled, ls, lab in series:
        axd.plot(x, y, ls=ls, color=c, lw=1.45, marker=m, ms=4.1 if m == "o" else 3.6,
                 mfc=c if filled else "white", mec=c, mew=1.15, zorder=3, label=lab)
    axd.set_yscale("log")
    axd.set_ylim(0.22, 175)
    axd.set_xlim(-0.32, 6.25)
    axd.set_xticks(x)
    axd.set_xticklabels(labels, fontsize=6.1)
    axd.set_xlabel("Relative ego-motion dose $\\tilde{d}_t$ (camera shift / object size)", fontsize=6.5)
    axd.set_ylabel("ID switches / 1,000 GT boxes", fontsize=6.5)

    ends = [
        ("VisDrone, no CMC", vd["off"][-1], 0.94, RED),
        ("UAVDT, no CMC",    ua["off"][-1], 1.06, "#8E241C"),
        ("UAVDT, + CMC (Ours)",    ua["sof"][-1], 1.24, TEAL),
        ("VisDrone, + CMC (Ours)", vd["sof"][-1], 0.72, BLUE),
    ]
    for lab, yv, fac, col in ends:
        axd.annotate(lab, (4, yv), xytext=(4.15, yv * fac), fontsize=5.4, fontweight="bold",
                     color=col, va="center", ha="left", annotation_clip=False)

    axd.annotate("", xy=(3.72, vd["sof"][-1]), xytext=(3.72, vd["off"][-1]),
                 arrowprops=dict(arrowstyle="<->", color=NAVY, lw=0.85, shrinkA=1.5, shrinkB=1.5, mutation_scale=5.5),
                 zorder=6)
    axd.plot([3.72, 4.0], [vd["off"][-1], vd["off"][-1]], color=BORDER, lw=0.55, ls=":", zorder=2)
    axd.plot([3.72, 4.0], [vd["sof"][-1], vd["sof"][-1]], color=BORDER, lw=0.55, ls=":", zorder=2)
    axd.text(2.35, 42.0, "30×–38× surge\nwithout CMC", fontsize=5.2, fontweight="bold",
             color=RED, ha="center", va="center", linespacing=1.15)
    axd.plot([3.05, 3.72], [42.0, 42.0], color=RED, lw=0.65, ls=":", zorder=5)

    bg.text(0.010, 0.494, "d", fontsize=9.4, fontweight="bold", color=NAVY, ha="left", va="top")
    axd.set_title("Shared Failure Mechanism Across Benchmarks", fontsize=6.7, fontweight="bold", color=INK, pad=4)

    axe.axvspan(1.5, 4.48, color=SOFT, alpha=0.95, zorder=0)
    axe.axvline(1.5, color=BORDER, lw=0.75, ls="--", zorder=1)
    w = 0.37
    sv = 100.0 * gt_vd / gt_vd.sum()
    su = 100.0 * gt_ua / gt_ua.sum()
    axe.bar(x - w / 2 - 0.01, sv, w, color=NAVY, edgecolor="white", lw=0.45,
            label="VisDrone2019-MOT test-dev", zorder=3)
    axe.bar(x + w / 2 + 0.01, su, w, color="#9FB8D1", hatch="////", edgecolor="white", lw=0.45,
            label="UAVDT-M test", zorder=3)
    for i in range(2, 5):
        axe.text(x[i] - w / 2 - 0.01, sv[i] + 1.8, f"{sv[i]:.1f}", fontsize=5.2,
                 ha="center", color=NAVY, fontweight="bold")
        axe.text(x[i] + w / 2 + 0.01, su[i] + 1.8, f"{su[i]:.1f}", fontsize=5.2,
                 ha="center", color=INK2)
    hv = 100.0 * gt_vd[2:].sum() / gt_vd.sum()
    hu = 100.0 * gt_ua[2:].sum() / gt_ua.sum()
    axe.text(2.96, 53.0,
             f"Exposure ($\\tilde{{d}}_t \\geq 0.1$): 9× disparity\nVisDrone: {hv:.1f}%  (+2.2–4.7 HOTA; 51.4 cal.)\nUAVDT:    {hu:.1f}%  (TOST equiv. to 0)",
             fontsize=5.2, ha="center", va="center", color=INK, fontweight="bold",
             linespacing=1.30,
             bbox=dict(boxstyle="square,pad=0.30", fc="white", ec="#334155", lw=0.65, alpha=0.96))
    axe.set_xticks(x)
    axe.set_xticklabels(labels, fontsize=6.1)
    axe.set_xlabel("Relative ego-motion dose $\\tilde{d}_t$", fontsize=6.5)
    axe.set_ylabel("Share of GT boxes (%)", fontsize=6.5)
    axe.set_ylim(0, 96)
    axe.legend(loc="upper right", fontsize=5.4, borderaxespad=0.22)
    bg.text(0.535, 0.494, "e", fontsize=9.4, fontweight="bold", color=NAVY, ha="left", va="top")
    axe.set_title("Nine-Fold Exposure Gap Explains Benchmark Divergence", fontsize=6.7, fontweight="bold", color=INK, pad=4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
