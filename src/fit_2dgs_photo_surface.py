"""Fit a single smooth 2DGS surface to a photograph's mapped depths."""

import numpy as np
from scipy.spatial.transform import Rotation


def _basis(coordinates, degree):
    x, y = coordinates.T
    terms = [np.ones(len(coordinates)), x, y]
    if degree == 2:
        terms.extend((x * x, x * y, y * y))
    return np.column_stack(terms)


def _robust_fit(design, values):
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("surface depth samples do not constrain the surface fit")
    for _ in range(8):
        residual = values - design @ coefficients
        deviation = abs(residual - np.median(residual))
        scale = max(1.4826 * float(np.median(deviation)), 1e-10)
        weights = 1 / np.sqrt(1 + (deviation / (2.5 * scale)) ** 2)
        updated = np.linalg.lstsq(design * weights[:, None], values * weights, rcond=None)[0]
        if np.max(abs(updated - coefficients)) < 1e-10:
            return updated
        coefficients = updated
    return coefficients


def fit_photo_surface(pixel_xy, surface_depth_m, camera_matrix, evaluation_xy, sigma_pixels=0.5):
    """Return camera-frame centers, WXYZ tangent rotations, linear scales and fit stats.

    Depths are optical-axis meters. Evaluation coordinates are OpenCV pixel centers.
    Each returned disk is the projection of an isotropic image-space Gaussian onto
    the fitted surface, with standard deviation sigma_pixels before projection.
    """
    pixels = np.asarray(pixel_xy, dtype=np.float64)
    depths = np.asarray(surface_depth_m, dtype=np.float64)
    evaluation = np.asarray(evaluation_xy, dtype=np.float64)
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or depths.shape != (len(pixels),):
        raise ValueError("expected matching Nx2 pixels and N optical-axis depths")
    if evaluation.ndim != 2 or evaluation.shape[1] != 2 or not len(evaluation) or not np.isfinite(evaluation).all():
        raise ValueError("expected a nonempty Nx2 array of finite evaluation pixels")
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or np.any(np.diag(matrix)[:2] <= 0) or not np.allclose(matrix[2], [0, 0, 1])):
        raise ValueError("expected a finite pinhole camera matrix with positive focal lengths")
    if not np.isfinite(sigma_pixels) or sigma_pixels <= 0:
        raise ValueError("sigma_pixels must be finite and positive")

    use = np.isfinite(pixels).all(axis=1) & np.isfinite(depths) & (depths > 0)
    pixels, depths = pixels[use], depths[use]
    if len(pixels) < 6:
        raise ValueError("at least six valid depth samples are required")
    origin = pixels.mean(axis=0)
    offsets = pixels - origin
    _, axes = np.linalg.eigh(offsets.T @ offsets)
    span = np.std(offsets @ axes, axis=0)
    if np.any(span < 1e-8):
        raise ValueError("surface depth samples must span both image axes")
    pixel_to_fit = axes / span
    coordinates = offsets @ pixel_to_fit
    evaluated = (evaluation - origin) @ pixel_to_fit
    inverse_depth = 1 / depths

    degree = 1
    plane = _basis(coordinates, degree)
    values = _robust_fit(plane, inverse_depth)
    evaluated_inverse = _basis(evaluated, degree) @ values
    if (evaluated_inverse <= 0).any():
        raise ValueError("surface extrapolates behind the camera; reduce the evaluation area")
    plane_error = np.percentile(abs(1 / (plane @ values) - depths), 90)
    quadratic = _basis(coordinates, 2)
    if np.linalg.matrix_rank(quadratic) == quadratic.shape[1]:
        candidate = _robust_fit(quadratic, inverse_depth)
        training_inverse = quadratic @ candidate
        prediction_inverse = _basis(evaluated, 2) @ candidate
        if np.all(training_inverse > 0) and np.all(prediction_inverse > 0):
            error = np.percentile(abs(1 / training_inverse - depths), 90)
            span_m = np.percentile(depths, 95) - np.percentile(depths, 5)
            max_extrapolation = max(0.05 * np.median(depths), 4 * span_m)
            deviation = np.max(abs(1 / prediction_inverse - 1 / evaluated_inverse))
            if plane_error - error > max(0.0005, 0.05 * plane_error) and deviation <= max_extrapolation:
                degree, values, evaluated_inverse = 2, candidate, prediction_inverse

    gradient = np.broadcast_to(values[1:3], (len(evaluated), 2)).copy()
    if degree == 2:
        x, y = evaluated.T
        gradient[:, 0] += 2 * values[3] * x + values[4] * y
        gradient[:, 1] += values[4] * x + 2 * values[5] * y
    inverse_gradient = gradient @ pixel_to_fit.T
    evaluated_depth = 1 / evaluated_inverse
    depth_gradient = -inverse_gradient * evaluated_depth[:, None] ** 2

    inverse_camera = np.linalg.inv(matrix)
    rays = np.column_stack((evaluation, np.ones(len(evaluation)))) @ inverse_camera.T
    centers = rays * evaluated_depth[:, None]
    tangent_jacobian = rays[:, :, None] * depth_gradient[:, None, :]
    tangent_jacobian += evaluated_depth[:, None, None] * inverse_camera[None, :, :2]
    tangents, scales, _ = np.linalg.svd(tangent_jacobian, full_matrices=False)
    normal = np.cross(tangents[:, :, 0], tangents[:, :, 1])
    reverse = np.einsum("ij,ij->i", normal, centers) > 0
    tangents[reverse, :, 1] *= -1
    normal[reverse] *= -1
    local_to_camera = np.concatenate((tangents, normal[:, :, None]), axis=2)
    rotations = Rotation.from_matrix(local_to_camera).as_quat(scalar_first=True, canonical=True)

    predicted_inverse = _basis(coordinates, degree) @ values
    errors = abs(1 / predicted_inverse - depths)
    diagnostics = {
        "inverse_depth_degree": degree,
        "depth_fit_samples": len(depths),
        "median_absolute_depth_error_m": float(np.median(errors)),
        "p90_absolute_depth_error_m": float(np.percentile(errors, 90)),
        "sigma_image_pixels": float(sigma_pixels),
    }
    return centers, rotations, scales * sigma_pixels, diagnostics
