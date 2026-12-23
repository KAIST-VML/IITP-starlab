"""
Evaluation metrics for 2D facial landmark estimation.

Supported metrics:
    - Mean Landmark Error (MLE)
    - Normalized Mean Error (NME)
"""

import numpy as np


def _validate_landmarks(pred, gt):
    """Validate predicted and ground-truth landmark arrays."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)

    if pred.shape != gt.shape:
        raise ValueError(
            f"Shape mismatch: pred {pred.shape}, gt {gt.shape}"
        )

    if pred.ndim not in (2, 3) or pred.shape[-1] != 2:
        raise ValueError(
            "Expected landmark shape (N, 2) or (B, N, 2)."
        )

    if pred.size == 0:
        raise ValueError("Landmark arrays must not be empty.")

    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError("Landmarks must contain only finite values.")

    return pred, gt


def get_denom(gt):
    """
    Compute the normalization factor from the bounding box
    of ground-truth landmarks.

    Args:
        gt (np.ndarray): Ground-truth landmarks of shape
            (N, 2) or (B, N, 2).

    Returns:
        float or np.ndarray: Square root of the bounding box area.
    """
    gt = np.asarray(gt, dtype=np.float64)

    width = np.ptp(gt[..., 0], axis=-1)
    height = np.ptp(gt[..., 1], axis=-1)

    denom = np.sqrt(width * height)

    if np.any(denom <= 0):
        raise ValueError(
            "Ground-truth landmarks have a degenerate bounding box."
        )

    return denom


def mean_landmark_error(pred, gt):
    """
    Compute the mean Euclidean distance between predicted
    and ground-truth landmarks.

    Args:
        pred (np.ndarray): Predicted landmarks of shape
            (N, 2) or (B, N, 2).
        gt (np.ndarray): Ground-truth landmarks of the same shape.

    Returns:
        float or np.ndarray: Mean landmark error in pixels.
            Returns a scalar for a single sample or an array
            of shape (B,) for a batch.
    """
    pred, gt = _validate_landmarks(pred, gt)

    distances = np.linalg.norm(pred - gt, axis=-1)

    return np.mean(distances, axis=-1)


def normalized_mean_error(pred, gt):
    """
    Compute the normalized mean error (NME) as a percentage.

    The mean landmark error is normalized by the square root
    of the ground-truth bounding box area.

    Args:
        pred (np.ndarray): Predicted landmarks of shape
            (N, 2) or (B, N, 2).
        gt (np.ndarray): Ground-truth landmarks of the same shape.

    Returns:
        float or np.ndarray: Normalized mean error in percent.
            Returns a scalar for a single sample or an array
            of shape (B,) for a batch.
    """
    mle = mean_landmark_error(pred, gt)
    denom = get_denom(gt)

    return (mle / denom) * 100.0
