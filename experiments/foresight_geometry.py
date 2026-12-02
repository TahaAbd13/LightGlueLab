"""Offline pose supervision and metrics. Never imported by the inference model."""

import cv2
import numpy as np


def camera_points(points, intrinsics):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    rays = homogeneous @ np.linalg.inv(intrinsics).T
    return rays[:, :2] / rays[:, 2:]


def pose_errors(rotation, translation, ground_truth):
    cosine = (np.trace(rotation.T @ ground_truth[:3, :3]) - 1) / 2
    rotation_error = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    a, b = translation.reshape(3), ground_truth[:3, 3]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-12:
        return float("inf"), float("inf")
    # Essential geometry determines translation direction only, up to sign.
    cosine = abs(np.dot(a, b) / norm)
    translation_error = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    return float(rotation_error), float(translation_error)


def epipolar_errors(points0, points1, k0, k1, transform):
    p0 = np.column_stack((camera_points(points0, k0), np.ones(len(points0))))
    p1 = np.column_stack((camera_points(points1, k1), np.ones(len(points1))))
    tx, ty, tz = transform[:3, 3]
    skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
    essential = skew @ transform[:3, :3]
    if np.linalg.norm(essential) < 1e-12:
        return np.full(len(points0), np.inf)
    line1 = p0 @ essential.T
    line0 = p1 @ essential
    residual = np.sum(p1 * line1, axis=1) ** 2
    return residual * (
        1 / np.maximum(np.sum(line1[:, :2] ** 2, axis=1), 1e-15)
        + 1 / np.maximum(np.sum(line0[:, :2] ** 2, axis=1), 1e-15)
    )


def evaluate_geometry(
    points0,
    points1,
    k0,
    k1,
    transform,
    tau=10.0,
    ransac_pixels=1.0,
    epipolar_threshold=1e-4,
    seed=0,
):
    """Failure -> infinite pose errors and Q=0; never discard a failed pair.

    Intrinsics and points must use the same original-image coordinates. Pose
    error is max(rotation error, sign-invariant translation-direction error).
    Matching precision is GT symmetric epipolar precision, not RANSAC inlier rate.
    """
    if tau <= 0 or ransac_pixels <= 0 or epipolar_threshold <= 0:
        raise ValueError("Geometry scales and thresholds must be positive")
    points0, points1 = np.asarray(points0, float), np.asarray(points1, float)
    k0, k1, transform = [np.asarray(x, float) for x in (k0, k1, transform)]
    epi = epipolar_errors(points0, points1, k0, k1, transform)
    result = {
        "rotation_error": float("inf"),
        "translation_error": float("inf"),
        "pose_error": float("inf"),
        "quality": 0.0,
        "pose_success": False,
        "num_matches": len(points0),
        "num_correct": int((epi < epipolar_threshold).sum()),
        "precision": float((epi < epipolar_threshold).mean()) if len(epi) else 0.0,
    }
    if len(points0) < 5 or np.linalg.norm(transform[:3, 3]) < 1e-12:
        return result
    p0, p1 = camera_points(points0, k0), camera_points(points1, k1)
    if not np.isfinite(p0).all() or not np.isfinite(p1).all():
        return result
    threshold = ransac_pixels / np.mean([k0[0, 0], k0[1, 1], k1[0, 0], k1[1, 1]])
    cv2.setRNGSeed(int(seed) % (2**31 - 1))
    try:
        essential, mask = cv2.findEssentialMat(
            p0,
            p1,
            np.eye(3),
            method=cv2.RANSAC,
            prob=0.99999,
            threshold=threshold,
            maxIters=10000,
        )
        if essential is None or mask is None or not np.isfinite(essential).all():
            return result
        best = None
        for candidate in np.asarray(essential).reshape(-1, 3, 3):
            count, rotation, translation, _ = cv2.recoverPose(
                candidate, p0, p1, np.eye(3), mask=mask.copy()
            )
            if count >= 5 and (best is None or count > best[0]):
                best = (count, rotation, translation)
        if best is None:
            return result
        r, t = pose_errors(best[1], best[2], transform)
        error = max(r, t)
        if np.isfinite(error):
            result.update(
                rotation_error=r,
                translation_error=t,
                pose_error=error,
                quality=float(np.exp(-error / tau)),
                pose_success=True,
            )
    except cv2.error:
        pass
    return result

