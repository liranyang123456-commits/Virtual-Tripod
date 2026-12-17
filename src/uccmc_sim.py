#!/usr/bin/env python3
"""Monte-Carlo check of the warp-induced position covariance (UC-CMC).

Claim (Proposition 4 of the v0.6 draft): fit a similarity by least squares
to N static matches with i.i.d. errors of covariance sigma^2 I, and map a
track centre c through the fitted warp. Then the mapped centre is unbiased
and

    Cov(c') = sigma^2 / N * (1 + |c - pbar|^2 / D^2) * I_2 ,

where pbar is the centroid of the matches and D^2 their mean squared
distance from it. The noise variance is estimated from the inlier
residuals as RSS / (2N - 4).

The fit uses cv2.estimateAffinePartial2D with RANSAC (BoxMOT's SOF call,
threshold 3 px) on a 192 x 108 working frame, so the check also covers
OpenCV's Levenberg-Marquardt refinement on the inliers.

Prints, per setting, the ratio of the empirical to the predicted standard
deviation at several track positions (should be close to 1) and the
coverage of a nominal 95% interval built from the estimated sigma.
Only numpy and OpenCV are needed; runs in seconds.
"""
import cv2
import numpy as np

W, H = 192, 108                 # SOF working frame for a 16:9 video
RNG = np.random.default_rng(20261216)


def similarity(theta, scale, t):
    c, s = scale * np.cos(theta), scale * np.sin(theta)
    return np.array([[c, -s, t[0]], [s, c, t[1]]])


def predicted_var(c, pts, sigma2):
    pbar = pts.mean(0)
    d2 = np.mean(np.sum((pts - pbar) ** 2, 1))
    return sigma2 / len(pts) * (1 + np.sum((c - pbar) ** 2, -1) / d2)


def run(n, sigma, trials=4000, spread="full"):
    M = similarity(np.deg2rad(0.4), 1.002, (6.0, -3.0))
    tracks = np.array([[W / 2, H / 2], [10, 10], [W - 10, H - 10],
                       [W - 5, 5]], float)
    if spread == "full":
        lo, hi = np.array([0.02 * W, 0.02 * H]), np.array([0.98 * W, 0.98 * H])
    else:                       # matches confined to the left third
        lo, hi = np.array([0.02 * W, 0.02 * H]), np.array([0.33 * W, 0.98 * H])
    pts = RNG.uniform(lo, hi, size=(n, 2))      # fixed design
    truth = tracks @ M[:, :2].T + M[:, 2]
    err, covered, s2hat = [], 0, []
    for _ in range(trials):
        q = pts @ M[:, :2].T + M[:, 2] + RNG.normal(0, sigma, size=(n, 2))
        A, inl = cv2.estimateAffinePartial2D(
            pts.astype(np.float32), q.astype(np.float32),
            method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if A is None:
            continue
        keep = inl.ravel() != 0
        p, qq = pts[keep], q[keep]
        res = qq - (p @ A[:, :2].T + A[:, 2])
        s2 = np.sum(res ** 2) / (2 * len(p) - 4)
        s2hat.append(s2)
        est = tracks @ A[:, :2].T + A[:, 2]
        e = est - truth
        err.append(e)
        sd = np.sqrt(predicted_var(tracks, p, s2))
        covered += np.sum(np.abs(e) <= 1.96 * sd[:, None])
    err = np.array(err)
    emp = err.std(0).mean(1)                     # per track, mean of x/y
    pred = np.sqrt(predicted_var(tracks, pts, sigma ** 2))
    cov = covered / (err.shape[0] * len(tracks) * 2)
    return emp / pred, cov, np.sqrt(np.mean(s2hat)) / sigma, err.mean(0)


def main():
    print("N  sigma  spread  sd ratio at [centre, corner, corner, corner]"
          "  95% coverage  sigma_hat/sigma  max |bias|")
    for spread in ("full", "left third"):
        for n in (12, 24, 48):
            for sigma in (0.1, 0.3):
                ratio, cov, srat, bias = run(n, sigma, spread=spread)
                print(f"{n:2d}  {sigma:.1f}  {spread:10s} "
                      f"{np.array2string(ratio, precision=3)}  {cov:.3f}"
                      f"  {srat:.3f}  {np.abs(bias).max():.4f}")


if __name__ == "__main__":
    main()
