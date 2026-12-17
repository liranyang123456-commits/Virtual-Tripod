#!/usr/bin/env python3
"""UC-CMC: uncertainty-aware, state-consistent camera-motion compensation.

The paper's analysis gives three facts that this module turns into a
method for any BoxMOT motion tracker:

1. State consistency (Sec. 3.4): similarity estimates are passed as exact
   similarities, so every state parameterisation takes the closed-form,
   shape-preserving update (done upstream by bench_project_sim.py).
2. Warp uncertainty (Proposition 4, checked by uccmc_sim.py): a similarity
   fitted by least squares to N static matches with residual variance
   sigma^2 maps a track centre c with covariance

       sigma^2 / N * (1 + |c - pbar|^2 / D^2) * I_2 ,

   pbar = centroid of the inlier matches, D^2 = their mean squared spread.
   We add this covariance to the position block of every warped track
   state, and optionally widen the IoU gate of each box by k standard
   deviations evaluated at the box centre.
3. Failure handling: BoxMOT's SOF silently returns the identity when it
   has too few matches or rejects its fit (cmc/sof.py: min_inliers 8,
   min_inlier_ratio 0.2), i.e. it assumes a still camera exactly when the
   camera motion is hardest to track. UC-CMC replaces those frames by the
   phase-correlation translation and adds a fallback variance.

Statistics are recorded from BoxMOT's own SOF code path: the module-level
cv2 seen by boxmot's sof.py is temporarily replaced by a proxy that
forwards every call and records the arguments and result of
estimateAffinePartial2D. The returned warps are therefore bit-identical
to the cached `sof` warps, which record_sof_stats() verifies.

Arms (cache names under cmc/<det_tag>/):
  uc_f    SOF exact similarity, phase-correlation fallback in failure frames
  uc_fc   uc_f + warp covariance in the track state
  uc_fcb  uc_fc + uncertainty-scaled IoU buffer (k = UC["k"])
State for the active frame is kept in STATE (set by ReplayUC.apply).
"""
from __future__ import annotations

import numpy as np

OK, REJECTED, NO_FIT = 0, 1, 2
STATE = {"stats": None, "k": 0.0, "cov": False}


# ------------------------------------------------------------ statistics
def fit_stats(p_w, q_w, inliers, A_w, scale_xy):
    """Inlier statistics of a working-frame similarity fit, in full-res px.

    p_w, q_w : (M, 2) matched points (previous, current), working frame
    inliers  : (M,) RANSAC mask from cv2.estimateAffinePartial2D
    A_w      : (2, 3) fitted warp in working coordinates
    scale_xy : (kx, ky) working size / full size (BoxMOT _preprocess_scale)
    Returns (n, pbar_x, pbar_y, d2, s2) with s2 the residual variance per
    coordinate, RSS / (2n - 4)."""
    keep = np.asarray(inliers).reshape(-1) != 0
    p = np.asarray(p_w, np.float64).reshape(-1, 2)[keep]
    q = np.asarray(q_w, np.float64).reshape(-1, 2)[keep]
    n = len(p)
    if n < 3:
        return n, np.nan, np.nan, np.nan, np.nan
    k = np.asarray(scale_xy, np.float64)
    res = (q - (p @ np.asarray(A_w)[:, :2].T + np.asarray(A_w)[:, 2])) / k
    pf = p / k
    pbar = pf.mean(0)
    d2 = float(np.mean(np.sum((pf - pbar) ** 2, 1)))
    s2 = float(np.sum(res ** 2) / (2 * n - 4))
    return n, float(pbar[0]), float(pbar[1]), d2, s2


def position_var(c, st):
    """Warp-induced variance (px^2, per coordinate) at centres c (..., 2).

    st: dict with n, pbar (2,), d2, s2, extra (px^2) and, for fallback
    frames, rot2 (rad^2) about the image centre c0."""
    c = np.asarray(c, np.float64)
    v = np.full(c.shape[:-1], float(st.get("extra", 0.0)))
    n, d2, s2 = st.get("n", 0), st.get("d2", np.nan), st.get("s2", np.nan)
    if n >= 3 and np.isfinite(d2) and d2 > 0 and np.isfinite(s2):
        r2 = np.sum((c - np.asarray(st["pbar"])) ** 2, -1)
        v = v + s2 / n * (1.0 + r2 / d2)
    rot2 = float(st.get("rot2", 0.0))
    if rot2 > 0:
        v = v + rot2 * np.sum((c - np.asarray(st["c0"])) ** 2, -1)
    return v


# -------------------------------------------------- recording BoxMOT SOF
class _Recorder:
    """Proxy for the cv2 module used inside boxmot's sof.py."""

    def __init__(self, real):
        self._real = real
        self.rec = None

    def __getattr__(self, name):
        return getattr(self._real, name)

    def estimateAffinePartial2D(self, p, q, *args, **kw):  # noqa: N802
        H, inl = self._real.estimateAffinePartial2D(p, q, *args, **kw)
        self.rec = (np.array(p).reshape(-1, 2), np.array(q).reshape(-1, 2),
                    None if inl is None else np.array(inl).reshape(-1),
                    None if H is None else np.array(H, np.float64))
        return H, inl


def record_sof_stats(frames, masks):
    """Run BoxMOT's SOF exactly as bench_prep.warps_boxmot('sof') does and
    return (warps (T,3,3), stats (T,6): status, n, pbar_x, pbar_y, d2, s2).

    masks[k]: (m, 4) xyxy boxes passed to SOF.apply (detector boxes with
    conf >= 0.1, as in the cache), or None for the blind arm."""
    import cv2
    from boxmot.trackers.common.motion.cmc import sof as sofmod
    from boxmot.trackers.common.motion.cmc.registry import get_cmc_method

    cv2.setRNGSeed(0)
    cmc = get_cmc_method("sof")()
    real = sofmod.cv2
    proxy = _Recorder(real)
    warps, stats = [], []
    sofmod.cv2 = proxy
    try:
        for k, im in enumerate(frames):
            proxy.rec = None
            W = np.asarray(cmc.apply(im, masks[k]), np.float64)
            W3 = np.vstack([W, [0, 0, 1]]) if W.shape == (2, 3) else W
            warps.append(W3)
            row = [NO_FIT, 0, np.nan, np.nan, np.nan, np.nan]
            if proxy.rec is not None:
                p, q, inl, H = proxy.rec
                identity = np.allclose(W3, np.eye(3), atol=0, rtol=0)
                if H is None or inl is None or identity:
                    row[0] = REJECTED
                else:
                    n, px, py, d2, s2 = fit_stats(p, q, inl, H,
                                                  cmc._preprocess_scale)
                    row = [OK, n, px, py, d2, s2]
            stats.append(row)
    finally:
        sofmod.cv2 = real
    return np.stack(warps), np.asarray(stats, np.float64)


# ------------------------------------------------------- fallback warps
def fallback_warps(sof_sim, pc, status):
    """SOF exact-similarity warps with failure frames replaced by the
    phase-correlation translation. Frame 0 (no previous frame) stays I."""
    out = np.array(sof_sim, np.float64, copy=True)
    bad = np.asarray(status) != OK
    bad[0] = False
    out[bad] = pc[bad]
    return out, bad


def frame_stats(stats, bad, W, H, fallback_var, fallback_rot2):
    """Per-frame dicts for position_var(). Failure frames carry the
    fallback variance (translation error of phase correlation, px^2 per
    coordinate) and an unmodelled rotation (rad^2) about the image centre;
    other frames carry the Proposition-4 statistics of the SOF fit."""
    c0 = (W / 2.0, H / 2.0)
    out = []
    for k, (s, n, px, py, d2, s2) in enumerate(stats):
        if k == 0:
            out.append(None)
        elif bad[k]:
            out.append({"n": 0, "extra": fallback_var, "rot2": fallback_rot2,
                        "c0": c0})
        else:
            out.append({"n": int(n), "pbar": (px, py), "d2": d2, "s2": s2,
                        "c0": c0})
    return out


# ------------------------------------------------------------- patches
def install_state_patch():
    """Add the frame's warp covariance to every warped track state.

    BoxMOT 26 routes every tracker's CMC state update through
    MotionModelAdapter.transform_states(means (n, dim_x), covariances
    (n, dim_x, dim_x), transform); x, y (box centre) are the first two
    state components in all five parameterisations. The variance is
    evaluated at the pre-warp centres, the coordinates in which pbar is
    measured. Inactive unless STATE["cov"] is set."""
    from boxmot.trackers.common.motion import models as mm
    A = mm.MotionModelAdapter
    if getattr(A.transform_states, "_uccmc", False):
        return
    orig = A.transform_states

    def patched(self, means, covariances, transform, *args, **kw):
        out = orig(self, means, covariances, transform, *args, **kw)
        st = STATE["stats"]
        if not STATE["cov"] or st is None or len(np.asarray(means)) == 0:
            return out
        v = position_var(np.asarray(means, np.float64)[:, :2], st)
        P = np.array(out[1], np.float64, copy=True)
        P[:, 0, 0] += v
        P[:, 1, 1] += v
        return (out[0], P) + tuple(out[2:])

    patched._uccmc = True
    A.transform_states = patched


def grow_uncertain(b, k):
    """Enlarge xyxy boxes by k standard deviations of the warp-induced
    position error at their centres (the association-gate component)."""
    st = STATE["stats"]
    if k <= 0 or st is None:
        return b
    b = np.array(b, np.float64, copy=True)
    if b.size == 0:
        return b
    c = np.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2],
                 -1)
    g = k * np.sqrt(position_var(c, st))
    b[..., 0] -= g
    b[..., 1] -= g
    b[..., 2] += g
    b[..., 3] += g
    return b


class ReplayUC:
    """BoxMOT CMC adapter replaying warps and publishing frame statistics."""

    grayscale = False
    requires_frame_pixels = False

    def __init__(self, warps, fstats, cov, k):
        self.warps = np.asarray(warps, np.float64)
        self.fstats = fstats
        self.cov, self.kb = bool(cov), float(k)
        self.k = 0

    def apply(self, img, dets=None):
        i = self.k
        H = self.warps[i] if i < len(self.warps) else np.eye(3)
        STATE["stats"] = self.fstats[i] if i < len(self.fstats) else None
        STATE["cov"], STATE["k"] = self.cov, self.kb
        self.k += 1
        return H[:2, :3].astype(np.float32).copy()

    def reset(self):
        self.k = 0


# ------------------------------------------------------------ self-test
def _selftest():
    rng = np.random.default_rng(0)
    th, s = np.deg2rad(0.3), 1.001
    A = np.array([[s * np.cos(th), -s * np.sin(th), 3.0],
                  [s * np.sin(th), s * np.cos(th), -1.5]])
    p = rng.uniform(5, 185, (40, 2))
    q = p @ A[:, :2].T + A[:, 2] + rng.normal(0, 0.2, (40, 2))
    n, px, py, d2, s2 = fit_stats(p, q, np.ones(40), A, (0.1, 0.1))
    assert n == 40 and abs(px - p[:, 0].mean() / 0.1) < 1e-9
    st = {"n": n, "pbar": (px, py), "d2": d2, "s2": s2}
    v0 = position_var(np.array([px, py]), st)
    assert abs(v0 - s2 / n) < 1e-12
    far = np.array([px + np.sqrt(d2), py])
    assert abs(position_var(far, st) - 2 * s2 / n) < 1e-9
    sof = np.repeat(np.eye(3)[None], 4, 0)
    sof[2, 0, 2] = 5.0
    pc = np.repeat(np.eye(3)[None], 4, 0)
    pc[:, 0, 2] = 7.0
    w, bad = fallback_warps(sof, pc, [OK, REJECTED, OK, NO_FIT])
    assert bad.tolist() == [False, True, False, True]
    assert w[1, 0, 2] == 7.0 and w[2, 0, 2] == 5.0 and w[0, 0, 2] == 0.0
    STATE["stats"] = {"n": 0, "extra": 4.0}
    g = grow_uncertain(np.array([[10.0, 10.0, 20.0, 20.0]]), 2.0)
    assert np.allclose(g, [[6, 6, 24, 24]])
    STATE["stats"] = None
    print("uccmc self-test passed")


if __name__ == "__main__":
    _selftest()
