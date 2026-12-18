"""
stereo_calibrate.py
===================
Step 4 of the spatial alignment pipeline.

Estimates the extrinsics (R, T) from the ZED left camera to the plate camera:
    X_plate = R @ X_zed + T     (OpenCV camera frames, metres)

The ZED intrinsics are always held fixed: they are the rectified SDK
intrinsics with zero distortion (print_zed_intrinsics.py), and the ZED depth
map is defined on exactly that grid.

Two methods are available for the plate camera (--method):

joint (default)
    The plate camera intrinsics (focal lengths, principal point, lens
    distortion) are solved together with R and T in one least-squares fit
    over both cameras' corner observations. Every pair contributes one board
    pose that must explain the ZED corners and the plate corners at the same
    time. The ZED intrinsics and the measured board square fix the metric
    distance of every board, so the plate focal length is measured against
    known distances instead of being inferred from the plate image alone.
    The plate intrinsics of step 2 are only the starting point.

    Why: from the plate image alone, focal length and board distance trade
    off. A board seen nearly face-on looks the same with a longer focal length
    further away as with a shorter focal length closer by, and inside a small
    board patch radial distortion looks almost like a change of scale. Unless
    the plate views contain strong tilts, a plate-only calibration can reach a
    low reprojection error with a biased focal length. With the intrinsics
    then held fixed, the extrinsics absorb that bias into the translation
    along the optical axis, and the result is correct only near the distances
    and image regions where the two errors cancel. Solving everything
    together removes this, because the ZED sees the same boards at measured
    distances.

    The distortion model is selected by K-fold cross-validation over the
    calibration pairs on the corner transfer error (ZED board pose -> R, T ->
    plate projection), the same quantity that validate_calibration.py grades
    on the held-out pairs. The simplest model within a small tolerance of the
    best is chosen. --model fixes the model instead.

fixed
    The plate camera intrinsics of step 2 are held fixed and only R and T
    are solved (six unknowns). This was the method of the pipeline up to
    dataset_05. It is correct when step 2 measured the focal length well,
    which requires strongly tilted plate views; it is kept for comparison.

Robustness and uncertainty (both methods):
    - Pairs whose error is far above the rest (for example a mis-synced pair)
      are removed once with a median/MAD rule, and the solve is repeated.
    - A bootstrap over the calibration pairs gives the standard deviation of
      every translation component and of the rotation (and, for the joint
      method, of the plate intrinsics). It measures noise in the pairs only;
      the held-out, distance-resolved results of validate_calibration.py are
      the check for bias.
    - The relative pose is also computed independently per pair from two
      separate board poses; the spread of these estimates shows how
      consistent the pairs are.

The runtime values for Unreal Engine use the solved R and T and the solved
plate camera matrix without the distortion; the displacement this omits is
reported here (plate_camera_runtime.displacement) and measured by
validate_calibration.py.

Outputs:
    data/json_output/<dataset>/spatial_calibration.json
    data/plots/<dataset>/spatial/plate_runtime_displacement.png (joint method;
        replaces the map of step 2 with the map of the jointly solved lens)

Usage:
    python3 spatial_alignment/stereo_calibrate.py --dataset <name>
        [--method joint|fixed] [--model pinhole|k1|k1_k2|k1_k2_tangential|k1_k2_k3_tangential]
        [--bootstrap N] [--folds 5]
"""

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

import calib_common as cc
from calibrate_plate_intrinsics import plot_displacement, runtime_displacement

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 300, 1e-10)
MAX_REJECTED_FRACTION = 0.2

METHODS = ("joint", "fixed")
# Distortion coefficients (OpenCV order k1, k2, p1, p2, k3) left free by each
# plate camera model, ordered from simplest to most complex. The names match
# calibrate_plate_intrinsics.py.
MODEL_FREE_COEFFS = {
    "pinhole": [],
    "k1": [0],
    "k1_k2": [0, 1],
    "k1_k2_tangential": [0, 1, 2, 3],
    "k1_k2_k3_tangential": [0, 1, 2, 3, 4],
}
MODEL_ORDER = list(MODEL_FREE_COEFFS)
# A more complex model must beat the best simpler one by more than this
# (cross-validated corner transfer RMS) to be selected.
SELECTION_TOLERANCE_REL = 0.02
SELECTION_TOLERANCE_ABS_PX = 0.01
DEFAULT_FOLDS = 5
# Default bootstrap resamples per method. A joint solve is slower than a
# fixed-intrinsics solve; 100 resamples keep the standard deviations within
# about 7 % of their value.
DEFAULT_BOOTSTRAP = {"joint": 100, "fixed": 200}
# A joint solution whose plate focal length differs from the starting value by
# more than this factor, or whose principal point lies outside the image, is
# treated as a failed (degenerate) solve.
FOCAL_BOUND_FACTOR = 2.0
# Convergence tolerance (relative change of cost and parameters) and
# iteration limit of one joint least-squares solve. A relative cost change of
# 1e-8 is far below the corner noise.
SOLVER_TOLERANCE = 1e-8
MAX_SOLVER_EVALUATIONS = 200


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def pair_arrays(frame, corners_3d):
    ids, pts_s, pts_z = cc.common_points(frame["plate"], frame["zed"])
    return (
        corners_3d[ids].astype(np.float32),
        pts_z.astype(np.float32),
        pts_s.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def rodrigues(rvec):
    """Rotation matrix of a rotation vector (Rodrigues formula)."""
    return rodrigues_batch(np.asarray(rvec, dtype=np.float64).reshape(1, 3))[0]


def rodrigues_batch(rvecs):
    """Rotation matrices (M, 3, 3) of M rotation vectors (M, 3)."""
    rvecs = np.asarray(rvecs, dtype=np.float64).reshape(-1, 3)
    theta = np.linalg.norm(rvecs, axis=1)
    safe = np.where(theta < 1e-12, 1.0, theta)
    k = rvecs / safe[:, None]
    Kx = np.zeros((len(rvecs), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2] = -k[:, 2], k[:, 1]
    Kx[:, 1, 0], Kx[:, 1, 2] = k[:, 2], -k[:, 0]
    Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 1], k[:, 0]
    s = np.where(theta < 1e-12, 0.0, np.sin(theta))[:, None, None]
    c = np.where(theta < 1e-12, 0.0, 1.0 - np.cos(theta))[:, None, None]
    return np.eye(3)[None] + s * Kx + c * (Kx @ Kx)


def project(X, K, D):
    """Projects camera-frame points (N, 3) with the OpenCV pinhole plus
    distortion model (k1, k2, p1, p2, k3). Returns (N, 2) pixels."""
    x = X[:, 0] / X[:, 2]
    y = X[:, 1] / X[:, 2]
    k1, k2, p1, p2, k3 = D
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1)


def rotation_angle_deg(Ra, Rb):
    """Angle of the rotation that takes Ra to Rb."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def essential_fundamental(R, T, K_z, K_s):
    """Essential and fundamental matrices of the pair (camera 1 ZED, camera 2
    plate camera), with the fundamental matrix scaled to F[2, 2] = 1 as in
    OpenCV's stereoCalibrate."""
    t = np.asarray(T, dtype=np.float64).reshape(3)
    tx = np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])
    E = tx @ R
    F = np.linalg.inv(K_s).T @ E @ np.linalg.inv(K_z)
    if abs(F[2, 2]) > 1e-12:
        F = F / F[2, 2]
    return E, F


def zed_board_poses(obj, img_z, K_z, D_z):
    """Board pose seen by the ZED for every pair (None where PnP fails)."""
    return [cc.solve_board_pose(o, i, K_z, D_z) for o, i in zip(obj, img_z)]


def transfer_rms(obj, img_z, img_s, K_z, D_z, K_s, D_s, R, T):
    """Corner transfer error over a set of pairs: board pose from the ZED
    corners alone, moved with R and T, projected with the plate camera model
    and compared with the plate detections. Returns the RMS in plate pixels."""
    errors = []
    for o, iz, is_ in zip(obj, img_z, img_s):
        pose = cc.solve_board_pose(o, iz, K_z, D_z)
        if pose is None:
            continue
        Rb, _ = cv2.Rodrigues(pose[0])
        X_zed = (Rb @ o.astype(np.float64).T).T + pose[1].reshape(3)
        X_plate = (R @ X_zed.T).T + np.asarray(T).reshape(3)
        proj = project(X_plate, K_s, np.asarray(D_s, dtype=np.float64).reshape(-1)[:5])
        errors.append(np.linalg.norm(proj - is_.reshape(-1, 2), axis=1))
    return cc.rms(np.concatenate(errors)) if errors else float("nan")


# ---------------------------------------------------------------------------
# Fixed-intrinsics solve
# ---------------------------------------------------------------------------
def solve_fixed(obj, img_z, img_s, K_z, D_z, K_s, D_s, zed_size):
    """Stereo solve with both cameras' intrinsics fixed. Camera 1 is the ZED,
    camera 2 the plate camera."""
    out = cv2.stereoCalibrateExtended(
        obj,
        img_z,
        img_s,
        K_z,
        D_z,
        K_s,
        D_s,
        zed_size,
        None,
        None,
        flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=CRITERIA,
    )
    rms, R, T, E, F, per_view = out[0], out[5], out[6], out[7], out[8], out[11]
    per_view = np.asarray(per_view).reshape(-1, 2)
    combined = np.sqrt(np.mean(per_view**2, axis=1))
    return {
        "rms": float(rms),
        "R": R,
        "T": T.reshape(3),
        "E": E,
        "F": F,
        "per_view": combined,
        "K_s": np.asarray(K_s, dtype=np.float64),
        "D_s": np.asarray(D_s, dtype=np.float64).reshape(-1)[:5],
        "intrinsics_std": None,
    }


# ---------------------------------------------------------------------------
# Joint solve
# ---------------------------------------------------------------------------
class JointProblem:
    """Least-squares problem over the plate intrinsics, R, T and one board
    pose per pair.

    Parameter vector:
        fx, fy, cx, cy, free distortion coefficients of the model,
        rvec (3) and T (3) of the extrinsics,
        rvec (3) and tvec (3) of the board in the ZED frame, per pair.
    Residuals per pair: ZED reprojection (x, y per corner) followed by plate
    reprojection (x, y per corner), all in pixels of the respective camera.
    """

    def __init__(self, obj, img_z, img_s, K_z, D_z, model):
        self.obj = [np.asarray(o, dtype=np.float64).reshape(-1, 3) for o in obj]
        self.img_z = [np.asarray(i, dtype=np.float64).reshape(-1, 2) for i in img_z]
        self.img_s = [np.asarray(i, dtype=np.float64).reshape(-1, 2) for i in img_s]
        self.K_z = np.asarray(K_z, dtype=np.float64)
        self.D_z = np.asarray(D_z, dtype=np.float64).reshape(-1)[:5]
        self.free = MODEL_FREE_COEFFS[model]
        self.n_intr = 4 + len(self.free)
        self.n_global = self.n_intr + 6
        self.n_pairs = len(self.obj)
        self.n_points = [len(o) for o in self.obj]
        # All corners stacked, with the index of the pair each one belongs to,
        # so the residuals of every pair are evaluated in one vectorised pass.
        self.all_obj = np.concatenate(self.obj)
        self.all_z = np.concatenate(self.img_z)
        self.all_s = np.concatenate(self.img_s)
        self.pair_of = np.concatenate([np.full(n, k) for k, n in enumerate(self.n_points)])
        self.offsets = np.concatenate([[0], np.cumsum(self.n_points)])

    def pack(self, K_s, D_s, R, T, poses):
        D_s = np.asarray(D_s, dtype=np.float64).reshape(-1)
        rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
        x = [K_s[0, 0], K_s[1, 1], K_s[0, 2], K_s[1, 2]]
        x += [D_s[i] if i < len(D_s) else 0.0 for i in self.free]
        x += rvec.reshape(3).tolist() + np.asarray(T, dtype=np.float64).reshape(3).tolist()
        for rb, tb in poses:
            x += np.asarray(rb).reshape(3).tolist() + np.asarray(tb).reshape(3).tolist()
        return np.asarray(x, dtype=np.float64)

    def unpack(self, x):
        K_s = cc.camera_matrix(x[0], x[1], x[2], x[3])
        D_s = np.zeros(5)
        for j, i in enumerate(self.free):
            D_s[i] = x[4 + j]
        g = self.n_intr
        R = rodrigues(x[g : g + 3])
        T = x[g + 3 : g + 6].copy()
        poses = []
        for k in range(self.n_pairs):
            b = self.n_global + 6 * k
            poses.append((x[b : b + 3].copy(), x[b + 3 : b + 6].copy()))
        return K_s, D_s, R, T, poses

    def all_residuals(self, x):
        """ZED and plate residuals of all corners: two (N, 2) arrays."""
        K_s, D_s, R, T, _ = self.unpack(x)
        board = x[self.n_global :].reshape(-1, 6)
        Rb = rodrigues_batch(board[:, :3])[self.pair_of]
        X_zed = np.einsum("nij,nj->ni", Rb, self.all_obj) + board[self.pair_of, 3:]
        X_plate = X_zed @ R.T + T
        rz = project(X_zed, self.K_z, self.D_z) - self.all_z
        rs = project(X_plate, K_s, D_s) - self.all_s
        return rz, rs

    def residuals(self, x):
        rz, rs = self.all_residuals(x)
        return np.concatenate([rz.ravel(), rs.ravel()])

    def sparsity(self):
        n = len(self.all_obj)
        n_par = self.n_global + 6 * self.n_pairs
        A = lil_matrix((4 * n, n_par), dtype=int)
        for k in range(self.n_pairs):
            a, b = self.offsets[k], self.offsets[k + 1]
            col = self.n_global + 6 * k
            # ZED residuals depend on the board pose only.
            A[2 * a : 2 * b, col : col + 6] = 1
            # Plate residuals depend on the intrinsics, R, T and the board pose.
            A[2 * n + 2 * a : 2 * n + 2 * b, : self.n_global] = 1
            A[2 * n + 2 * a : 2 * n + 2 * b, col : col + 6] = 1
        return A

    def per_pair_rms(self, x):
        """Per pair: RMS of the ZED residuals and of the plate residuals,
        combined as sqrt(mean of the two squared values) like
        stereoCalibrateExtended's per-view errors."""
        rz, rs = self.all_residuals(x)
        combined, plate_only = [], []
        for k in range(self.n_pairs):
            a, b = self.offsets[k], self.offsets[k + 1]
            ez = math.sqrt(float(np.mean(np.sum(rz[a:b] ** 2, axis=1))))
            es = math.sqrt(float(np.mean(np.sum(rs[a:b] ** 2, axis=1))))
            combined.append(math.sqrt((ez**2 + es**2) / 2.0))
            plate_only.append(es)
        return np.asarray(combined), np.asarray(plate_only)


def solve_joint(obj, img_z, img_s, K_z, D_z, K0, D0, R0, T0, model, image_size, poses0=None):
    """Joint solve of the plate intrinsics, R and T (see module docstring).

    K0, D0: starting plate intrinsics; R0, T0: starting extrinsics; poses0:
    starting board poses in the ZED frame (from ZED PnP when None).
    Returns a dict like solve_fixed, plus the standard deviations of the
    plate intrinsics from the inverse normal matrix ('intrinsics_std')."""
    prob = JointProblem(obj, img_z, img_s, K_z, D_z, model)
    if poses0 is None:
        poses0 = []
        for pose in zed_board_poses(prob.obj, prob.img_z, prob.K_z, prob.D_z):
            if pose is None:
                raise RuntimeError("ZED board pose could not be solved for a pair.")
            poses0.append((pose[0].reshape(3), pose[1].reshape(3)))
    x0 = prob.pack(K0, D0, R0, T0, poses0)
    # Unbounded trust-region solve: bounds make the reflective trust region
    # take very short steps here. The result is checked for plausibility
    # afterwards instead.
    res = least_squares(
        prob.residuals,
        x0,
        jac_sparsity=prob.sparsity(),
        method="trf",
        x_scale="jac",
        loss="linear",
        xtol=SOLVER_TOLERANCE,
        ftol=SOLVER_TOLERANCE,
        gtol=SOLVER_TOLERANCE,
        max_nfev=MAX_SOLVER_EVALUATIONS,
    )
    K_s, D_s, R, T, poses = prob.unpack(res.x)
    w, h = image_size
    for value, start in ((K_s[0, 0], K0[0, 0]), (K_s[1, 1], K0[1, 1])):
        if not (start / FOCAL_BOUND_FACTOR <= value <= start * FOCAL_BOUND_FACTOR):
            raise RuntimeError(f"Implausible plate focal length {value:.1f} px (start {start:.1f} px).")
    if not (0.0 <= K_s[0, 2] <= w and 0.0 <= K_s[1, 2] <= h):
        raise RuntimeError("Implausible plate principal point outside the image.")
    per_view, plate_per_view = prob.per_pair_rms(res.x)
    rms = float(np.sqrt(np.mean(res.fun**2) * 2))

    # Standard deviation of the intrinsics from the Gauss-Newton covariance,
    # scaled with the residual variance (same convention as OpenCV's
    # calibrateCameraExtended). Reported for information; the bootstrap is
    # the primary uncertainty.
    intr_std = None
    try:
        J = res.jac
        JTJ = (J.T @ J).toarray() if hasattr(J, "toarray") else J.T @ J
        dof = max(1, res.fun.size - res.x.size)
        sigma2 = float(res.fun @ res.fun) / dof
        cov = np.linalg.pinv(JTJ) * sigma2
        intr_std = np.sqrt(np.clip(np.diag(cov)[: prob.n_intr], 0, None)).tolist()
    except (np.linalg.LinAlgError, ValueError, MemoryError):
        pass

    E, F = essential_fundamental(R, T, K_z, K_s)
    return {
        "rms": rms,
        "R": R,
        "T": T,
        "E": E,
        "F": F,
        "per_view": per_view,
        "plate_per_view": plate_per_view,
        "K_s": K_s,
        "D_s": D_s,
        "poses": poses,
        "intrinsics_std": intr_std,
        "converged": bool(res.success),
        "nfev": int(res.nfev),
    }


# ---------------------------------------------------------------------------
# Model selection for the joint solve
# ---------------------------------------------------------------------------
def cross_validate_models(obj, img_z, img_s, K_z, D_z, K0, D0, R0, T0, image_size, folds):
    """K-fold cross-validation of every distortion model on the corner
    transfer error. Folds are interleaved over the calibration pairs, which
    pick_frames.py ordered by diversity, so every fold spans the variety of
    the data. Returns {model: {'cv_rms_px': ..., 'fold_rms_px': [...]}}."""
    n = len(obj)
    folds = max(2, min(folds, n))
    results = {}
    for model in MODEL_ORDER:
        fold_rms = []
        sq_sum, count = 0.0, 0
        for f in range(folds):
            test_idx = [i for i in range(n) if i % folds == f]
            train_idx = [i for i in range(n) if i % folds != f]
            try:
                sol = solve_joint(
                    [obj[i] for i in train_idx],
                    [img_z[i] for i in train_idx],
                    [img_s[i] for i in train_idx],
                    K_z,
                    D_z,
                    K0,
                    D0,
                    R0,
                    T0,
                    model,
                    image_size,
                )
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                fold_rms.append(float("nan"))
                continue
            e = transfer_rms(
                [obj[i] for i in test_idx],
                [img_z[i] for i in test_idx],
                [img_s[i] for i in test_idx],
                K_z,
                D_z,
                sol["K_s"],
                sol["D_s"],
                sol["R"],
                sol["T"],
            )
            fold_rms.append(e)
            if np.isfinite(e):
                pts = sum(len(img_s[i]) for i in test_idx)
                sq_sum += e**2 * pts
                count += pts
        results[model] = {
            "cv_rms_px": float(math.sqrt(sq_sum / count)) if count else float("nan"),
            "fold_rms_px": fold_rms,
        }
    return results


def select_model(cv_results):
    """Simplest model whose cross-validated error is within the tolerance of
    the best (same rule as calibrate_plate_intrinsics.py)."""
    finite = {m: r["cv_rms_px"] for m, r in cv_results.items() if np.isfinite(r["cv_rms_px"])}
    if not finite:
        raise SystemExit("[ERROR] No distortion model could be solved jointly.")
    best = min(finite.values())
    limit = best + max(SELECTION_TOLERANCE_REL * best, SELECTION_TOLERANCE_ABS_PX)
    for model in MODEL_ORDER:
        if model in finite and finite[model] <= limit:
            return model
    return min(finite, key=finite.get)


# ---------------------------------------------------------------------------
# Consistency and bootstrap
# ---------------------------------------------------------------------------
def per_pair_relative_poses(obj, img_z, img_s, K_z, D_z, K_s, D_s):
    """Relative pose from each pair on its own: board pose in each camera,
    then T_plate_board * inverse(T_zed_board)."""
    poses = []
    for o, iz, is_ in zip(obj, img_z, img_s):
        pz = cc.solve_board_pose(o, iz, K_z, D_z)
        ps = cc.solve_board_pose(o, is_, K_s, D_s)
        if pz is None or ps is None:
            continue
        Rz, _ = cv2.Rodrigues(pz[0])
        Rs, _ = cv2.Rodrigues(ps[0])
        R = Rs @ Rz.T
        T = ps[1].reshape(3) - R @ pz[1].reshape(3)
        poses.append((R, T))
    return poses


def consistency(poses, R_ref, T_ref):
    if not poses:
        return None
    T = np.array([t for _, t in poses])
    angles = [rotation_angle_deg(R_ref, r) for r, _ in poses]
    return {
        "n_pairs": len(poses),
        "translation_std_mm": (T.std(axis=0) * 1000).tolist(),
        "translation_median_minus_joint_mm": (
            (np.median(T, axis=0) - T_ref) * 1000
        ).tolist(),
        "rotation_deviation_median_deg": float(np.median(angles)),
        "rotation_deviation_max_deg": float(np.max(angles)),
    }


def bootstrap(method, data, K_z, D_z, zed_size, plate_size, sol, model, n, seed=0):
    """Standard deviation of R and T (and of the plate intrinsics for the
    joint method) over resamples of the calibration pairs."""
    obj, img_z, img_s = data
    rng = np.random.default_rng(seed)
    Ts, angles, intr = [], [], []
    m = len(obj)
    R_ref, T_ref = sol["R"], sol["T"]
    for _ in range(n):
        idx = rng.integers(0, m, m)
        if len(set(idx.tolist())) < 3:
            continue
        o = [obj[i] for i in idx]
        iz = [img_z[i] for i in idx]
        is_ = [img_s[i] for i in idx]
        try:
            if method == "fixed":
                b = solve_fixed(o, iz, is_, K_z, D_z, sol["K_s"], sol["D_s"], zed_size)
            else:
                b = solve_joint(
                    o,
                    iz,
                    is_,
                    K_z,
                    D_z,
                    sol["K_s"],
                    sol["D_s"],
                    R_ref,
                    T_ref,
                    model,
                    plate_size,
                    poses0=[sol["poses"][i] for i in idx],
                )
        except (cv2.error, RuntimeError, ValueError, np.linalg.LinAlgError):
            continue
        Ts.append(b["T"])
        angles.append(rotation_angle_deg(R_ref, b["R"]))
        K = b["K_s"]
        intr.append([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])
    if not Ts:
        return None
    Ts = np.array(Ts)
    out = {
        "n_resamples": len(Ts),
        "translation_std_mm": (Ts.std(axis=0) * 1000).tolist(),
        "rotation_std_deg": float(np.sqrt(np.mean(np.square(angles)))),
    }
    if method == "joint":
        out["plate_fx_fy_cx_cy_std_px"] = np.array(intr).std(axis=0).tolist()
    return out


# ---------------------------------------------------------------------------
# Solve with outlier rejection
# ---------------------------------------------------------------------------
def run_solution(label, solver, names, obj, img_z, img_s):
    """Runs a solver, removes pairs far above the rest once and solves again."""
    sol = solver(obj, img_z, img_s, None)
    per_view = sol["per_view"]
    bad, limit = cc.robust_outliers(per_view)
    rejected = {}
    if bad and len(bad) <= MAX_REJECTED_FRACTION * len(names):
        rejected = {names[i]: float(per_view[i]) for i in bad}
        keep = [i for i in range(len(names)) if i not in bad]
        names = [names[i] for i in keep]
        obj, img_z, img_s = (
            [obj[i] for i in keep],
            [img_z[i] for i in keep],
            [img_s[i] for i in keep],
        )
        poses = sol.get("poses")
        sol = solver(obj, img_z, img_s, [poses[i] for i in keep] if poses else None)
    elif bad:
        print(
            f"  [WARN] {label}: {len(bad)} pairs above {limit:.2f} px; too many to reject automatically."
        )
    print(
        f"  {label:8s} stereo RMS {sol['rms']:.3f} px over {len(names)} pairs"
        + (f", rejected {list(rejected)}" if rejected else "")
    )
    sol.update({"names": names, "obj": obj, "img_z": img_z, "img_s": img_s, "rejected": rejected})
    return sol


def solution_record(sol, model, method):
    R, T = sol["R"], sol["T"]
    rod, _ = cv2.Rodrigues(R)
    return {
        "method": method,
        "plate_model": model,
        "plate_camera_matrix": sol["K_s"].tolist(),
        "plate_distortion_coeffs": sol["D_s"].tolist(),
        "rotation_matrix_3x3": R.tolist(),
        "rotation_rodrigues": rod.flatten().tolist(),
        "rotation_degrees": np.degrees(rod).flatten().tolist(),
        "translation_metres": T.tolist(),
        "translation_cm": (T * 100).tolist(),
        "essential_matrix": np.asarray(sol["E"]).tolist(),
        "fundamental_matrix": np.asarray(sol["F"]).tolist(),
        "stereo_rms_px": sol["rms"],
        "per_pair_rms_px": {n: float(e) for n, e in zip(sol["names"], sol["per_view"])},
        "rejected_pairs": sol["rejected"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Estimate the ZED-to-plate extrinsics (and, with --method joint, the plate intrinsics)."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="joint",
        help="joint: plate intrinsics solved together with R and T (default). "
        "fixed: plate intrinsics of step 2 held fixed.",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_ORDER,
        default=None,
        help="Plate camera distortion model for --method joint. Default: selected by cross-validation.",
    )
    parser.add_argument(
        "--folds", type=int, default=DEFAULT_FOLDS, help="Cross-validation folds for the model selection."
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=None,
        help="Bootstrap resamples (0 disables). Default: 100 for joint, 200 for fixed.",
    )
    args = parser.parse_args()
    n_boot = DEFAULT_BOOTSTRAP[args.method] if args.bootstrap is None else args.bootstrap

    p = cc.paths(args.dataset)
    frames = cc.load_json(p["detections"], "inspect_detections.py")["frames"]
    selection = cc.load_json(p["pair_selection"], "pick_frames.py")
    zed_info = cc.load_json(p["zed_intrinsics"], "print_zed_intrinsics.py")
    plate_info = cc.load_json(p["plate_intrinsics"], "calibrate_plate_intrinsics.py")
    cc.check_board_matches(plate_info.get("board"), "calibrate_plate_intrinsics.py")
    K_z, D_z, zed_size = cc.load_zed_intrinsics(args.dataset)
    K_2, D_2, plate_size, model_2 = cc.load_plate_intrinsics(args.dataset, "physical")
    D_2 = np.asarray(D_2, dtype=np.float64).reshape(-1)[:5]
    D_2 = np.concatenate([D_2, np.zeros(5 - len(D_2))])
    corners_3d = cc.board_corners_3d()
    names = list(selection["calibration"])

    obj, img_z, img_s = zip(*(pair_arrays(frames[n], corners_3d) for n in names))
    obj, img_z, img_s = list(obj), list(img_z), list(img_s)

    print(f"\n{'=' * 60}\n  Stereo calibration - dataset: {args.dataset}\n{'=' * 60}\n")
    print(f"  Method                : {args.method}")
    print(
        f"  ZED  K (SDK rectified): fx {K_z[0, 0]:.3f} fy {K_z[1, 1]:.3f} cx {K_z[0, 2]:.3f} cy {K_z[1, 2]:.3f}"
    )
    print(
        f"  Plate K step 2 ({model_2}): fx {K_2[0, 0]:.3f} fy {K_2[1, 1]:.3f} cx {K_2[0, 2]:.3f} cy {K_2[1, 2]:.3f}"
    )
    print(f"  Plate distortion step 2 : {np.round(D_2, 5).tolist()}")
    print(
        f"  Board square length   : {cc.SQUARE_LENGTH * 1000:.3f} mm (sets the metric scale of T)"
    )
    print(f"  Calibration pairs     : {len(names)}\n")

    # Starting extrinsics for every joint solve: the fixed-intrinsics solution.
    start = solve_fixed(obj, img_z, img_s, K_z, D_z, K_2, D_2, zed_size)
    model_selection = None

    if args.method == "fixed":
        model = model_2

        def solver(o, iz, is_, _poses):
            return solve_fixed(o, iz, is_, K_z, D_z, K_2, D_2, zed_size)

    else:
        if args.model:
            model = args.model
            print(f"  Plate distortion model: {model} (--model)\n")
        else:
            t0 = time.time()
            print(f"  Selecting the plate distortion model ({args.folds}-fold cross-validation, corner transfer)...")
            cv_results = cross_validate_models(
                obj, img_z, img_s, K_z, D_z, K_2, D_2, start["R"], start["T"], plate_size, args.folds
            )
            model = select_model(cv_results)
            for m in MODEL_ORDER:
                r = cv_results[m]
                mark = "  <- selected" if m == model else ""
                print(f"    {m:20s} cross-validated transfer {r['cv_rms_px']:.3f} px{mark}")
            print(f"  ({time.time() - t0:.0f} s)\n")
            model_selection = {
                "folds": args.folds,
                "metric": "corner transfer RMS on held-out folds (plate pixels)",
                "results": cv_results,
                "selected": model,
                "rule": (
                    f"simplest model within {SELECTION_TOLERANCE_REL * 100:.0f} % "
                    f"(at least {SELECTION_TOLERANCE_ABS_PX} px) of the best"
                ),
            }

        def solver(o, iz, is_, poses):
            return solve_joint(
                o, iz, is_, K_z, D_z, K_2, D_2, start["R"], start["T"], model, plate_size, poses0=poses
            )

    sol = run_solution("stereo", solver, names, obj, img_z, img_s)
    R, T, K_s, D_s = sol["R"], sol["T"], sol["K_s"], sol["D_s"]
    if args.method == "joint" and not sol.get("converged", True):
        print("  [WARN] The joint solve stopped at its iteration limit; check the results.")

    poses = per_pair_relative_poses(sol["obj"], sol["img_z"], sol["img_s"], K_z, D_z, K_s, D_s)
    cons = consistency(poses, R, T)
    boot = None
    if n_boot > 0:
        t0 = time.time()
        boot = bootstrap(
            args.method,
            (sol["obj"], sol["img_z"], sol["img_s"]),
            K_z,
            D_z,
            zed_size,
            plate_size,
            sol,
            model,
            n_boot,
        )
        if args.method == "joint":
            print(f"  Bootstrap: {n_boot} joint solves ({time.time() - t0:.0f} s)")

    K_run = K_s.copy()
    D_run = np.zeros(5)
    disp_map, disp_stats = runtime_displacement(K_s, D_s, K_run, plate_size)
    if args.method == "joint":
        # The lens model used at runtime is the joint one, so the displacement
        # map of step 2 is replaced by the map of this model.
        os.makedirs(p["plots"], exist_ok=True)
        plot_displacement(
            disp_map, disp_stats, plate_size, os.path.join(p["plots"], "plate_runtime_displacement.png")
        )

    location_cm, rotator = cc.plate_pose_in_zed_ue(R, T)
    runtime_values = {
        "description": (
            "Values for M_ZED_DepthReproject (OpenCV frames, metres, pixels) and for "
            "BP_TrackerAnchor (Unreal axes, centimetres, degrees)."
        ),
        "Plate_FX": float(K_run[0, 0]),
        "Plate_FY": float(K_run[1, 1]),
        "Plate_CX": float(K_run[0, 2]),
        "Plate_CY": float(K_run[1, 2]),
        "Plate_Distortion_k1_k2_p1_p2_k3": [float(v) for v in D_s[:5]],
        "ZED_FX": float(K_z[0, 0]),
        "ZED_FY": float(K_z[1, 1]),
        "ZED_CX": float(K_z[0, 2]),
        "ZED_CY": float(K_z[1, 2]),
        "R_Row0": R[0].tolist(),
        "R_Row1": R[1].tolist(),
        "R_Row2": R[2].tolist(),
        "T_Metres": T.tolist(),
        "ImageWidth": int(plate_size[0]),
        "ImageHeight": int(plate_size[1]),
        "lens_offset_location_cm": {
            "X": float(location_cm[0]),
            "Y": float(location_cm[1]),
            "Z": float(location_cm[2]),
        },
        "lens_offset_rotation_deg": {
            "Pitch": rotator[0],
            "Yaw": rotator[1],
            "Roll": rotator[2],
        },
        "lens_offset_convention": (
            "Plate camera optical centre and orientation relative to the ZED left optical centre, "
            "in the ZED's local Unreal axes (X forward, Y right, Z up)."
        ),
    }

    plate_source = (
        "solved jointly with R and T in step 4 (stereo_calibrate.py --method joint)"
        if args.method == "joint"
        else "step 2 (calibrate_plate_intrinsics.py), held fixed"
    )
    payload = {
        "meta": {
            "dataset": args.dataset,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "opencv_version": cv2.__version__,
            "method": args.method,
            "zed_intrinsics_source": zed_info.get("source"),
            "zed_sdk_version": zed_info.get("sdk_version"),
            "valid_pairs_used": len(sol["names"]),
            "convention": "X_plate = R @ X_zed + T (OpenCV camera frames, metres)",
        },
        "board": cc.board_definition(),
        "zed_camera": {
            "camera_matrix": K_z.tolist(),
            "distortion_coeffs": D_z.tolist(),
            "image_size": list(zed_size),
            "model": "SDK rectified pinhole",
        },
        "plate_camera": {
            "camera_matrix": K_s.tolist(),
            "distortion_coeffs": D_s.tolist(),
            "image_size": list(plate_size),
            "model": model,
            "source": plate_source,
            "std_fx_fy_cx_cy_px": (sol["intrinsics_std"] or [None] * 4)[:4],
            "step2_camera_matrix": K_2.tolist(),
            "step2_distortion_coeffs": D_2.tolist(),
            "step2_model": model_2,
        },
        "plate_camera_runtime": {
            "camera_matrix": K_run.tolist(),
            "distortion_coeffs": D_run.tolist(),
            "image_size": list(plate_size),
            "model": f"{model} camera matrix, distortion removed",
            "displacement": disp_stats,
        },
        "plate_model_selection": model_selection,
        "extrinsics": solution_record(sol, model, args.method),
        "uncertainty": {"bootstrap": boot, "per_pair_consistency": cons},
        "runtime": runtime_values,
        "ue5_offset": {
            "X_cm": float(location_cm[0]),
            "Y_cm": float(location_cm[1]),
            "Z_cm": float(location_cm[2]),
        },
    }
    cc.save_json(p["calibration"], payload)

    if args.method == "joint":
        df = (K_s[0, 0] / K_2[0, 0] - 1.0) * 100
        print(
            f"\n  Plate K joint ({model})  : fx {K_s[0, 0]:.3f} fy {K_s[1, 1]:.3f} "
            f"cx {K_s[0, 2]:.3f} cy {K_s[1, 2]:.3f}  (fx {df:+.2f} % against step 2)"
        )
        print(f"  Plate distortion joint : {np.round(D_s, 5).tolist()}")
    rod_deg = np.degrees(cv2.Rodrigues(R)[0]).flatten()
    print(
        f"\n  Translation ZED->plate (m) : X={T[0]:+.4f}  Y={T[1]:+.4f}  Z={T[2]:+.4f}"
    )
    print(
        f"  Rotation (Rodrigues, deg) : {rod_deg[0]:+.3f}  {rod_deg[1]:+.3f}  {rod_deg[2]:+.3f}"
    )
    if boot:
        s = boot["translation_std_mm"]
        line = (
            f"  Bootstrap std             : T {s[0]:.1f} / {s[1]:.1f} / {s[2]:.1f} mm, "
            f"R {boot['rotation_std_deg']:.3f} deg"
        )
        if "plate_fx_fy_cx_cy_std_px" in boot:
            si = boot["plate_fx_fy_cx_cy_std_px"]
            line += f", plate fx {si[0]:.1f} cx {si[2]:.1f} cy {si[3]:.1f} px"
        print(line + f" ({boot['n_resamples']} resamples; pair noise only)")
    if cons:
        s = cons["translation_std_mm"]
        print(
            f"  Per-pair spread           : T {s[0]:.1f} / {s[1]:.1f} / {s[2]:.1f} mm, "
            f"R median {cons['rotation_deviation_median_deg']:.3f} deg"
        )
    print(
        f"  Distortion omitted at runtime: central 80 % max {disp_stats['max_central_80pct_px']:.2f} px, "
        f"full frame max {disp_stats['max_px']:.2f} px"
    )
    print(f"\n  Saved: {p['calibration']}\n")


if __name__ == "__main__":
    sys.exit(main())
