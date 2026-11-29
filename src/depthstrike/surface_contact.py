"""Offline local hand-surface experiment for a single aligned RGB-D frame."""
from dataclasses import dataclass

import numpy as np

from .spatial import camera_rays
from .types import vector3


@dataclass(frozen=True)
class SurfaceResult:
    status: str
    sampled_pixels: int
    support_pixels: int
    contact_points_m: tuple[tuple[float, float, float], ...]
    component_pixels: int = 0
    support_projected_area_m2: float = 0.
    reason: str = ""


def _take_component(first, remaining, depth, max_depth_jump):
    remaining.remove(first)
    component = [first]
    for y, x in component:
        for neighbor in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if neighbor in remaining and abs(depth[y, x] - depth[neighbor]) <= max_depth_jump:
                remaining.remove(neighbor)
                component.append(neighbor)
    return component


def _components(pixels, depth, max_depth_jump):
    remaining = set(pixels)
    for pixel in pixels:
        if pixel in remaining:
            yield _take_component(pixel, remaining, depth, max_depth_jump)


def _target_on_rays(rays, center, radius, depth_band):
    """Pixels whose positive-depth ray intersects the accepted part of the sphere."""
    a = np.sum(rays*rays, axis=-1)
    b = rays @ center
    discriminant = b*b - a*(center@center - radius*radius)
    root = np.sqrt(np.maximum(discriminant, 0))
    near_z = (b - root)/a
    far_z = (b + root)/a
    return ((discriminant >= 0) & (far_z > 0)
            & (far_z >= center[2] - depth_band)
            & (near_z <= center[2] + depth_band)
            & (center[2] + depth_band > 0))


def visible_hand_contact(frame, hand_mask, roi, center, radius, *, depth_band=.05,
                         min_support_pixels=6, min_component_pixels=12, max_depth_jump=.025,
                         seed_px=None, min_support_area_m2=None):
    """Test visible surface on a labelled hand mask with an optional palm pixel (x, y)."""
    if frame is None or hand_mask is None:
        return SurfaceResult("unknown", 0, 0, (), reason="missing_hand_region")
    center = vector3(center)
    if (not np.isfinite((radius, depth_band, max_depth_jump)).all()
            or min(radius, depth_band, max_depth_jump) <= 0
            or min_component_pixels < 1 or min_support_pixels < 1):
        raise ValueError("Surface support, radius and depth thresholds must be positive")
    if min_support_area_m2 is not None:
        min_support_area_m2 = float(min_support_area_m2)
        if not np.isfinite(min_support_area_m2) or min_support_area_m2 <= 0:
            raise ValueError("Minimum projected support area must be positive and finite")
    mask = np.asarray(hand_mask, dtype=bool)
    if mask.shape != frame.depth_m.shape:
        raise ValueError("Hand mask must align with depth")
    height, width = mask.shape
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Hand ROI must be a nonempty in-frame rectangle")
    if seed_px is not None and (
            not isinstance(seed_px, (list, tuple)) or len(seed_px) != 2
            or any(type(value) is not int for value in seed_px)
            or not (x0 <= seed_px[0] < x1 and y0 <= seed_px[1] < y1)):
        raise ValueError("Hand seed must be an integer (x, y) pixel inside the ROI")
    depth = frame.depth_m[y0:y1, x0:x1]
    part = mask[y0:y1, x0:x1]
    measured = part & np.isfinite(depth) & (depth > 0)
    count = int(measured.sum())
    if count < min_component_pixels or count * 2 < part.sum():
        return SurfaceResult("unknown", count, 0, (), reason="insufficient_depth_coverage")
    pixels = list(zip(*np.nonzero(measured)))
    if seed_px is not None:
        seed = (seed_px[1]-y0, seed_px[0]-x0)
        if not measured[seed]:
            return SurfaceResult("unknown", count, 0, (), reason="unobserved_hand_seed")
        component = _take_component(seed, set(pixels), depth, max_depth_jump)
    else:
        components = [group for group in _components(pixels, depth, max_depth_jump)
                      if len(group) >= min_component_pixels]
        if len(components) > 1:
            return SurfaceResult("unknown", count, 0, (), reason="ambiguous_hand_component")
        component = components[0] if components else []
    if len(component) < min_component_pixels:
        return SurfaceResult("unknown", count, 0, (), len(component), reason="insufficient_hand_component")

    rows, columns = np.asarray(component).T
    depths = depth[rows, columns]
    intrinsics = frame.intrinsics
    if frame.deproject is None:
        rays = camera_rays(intrinsics)[y0:y1, x0:x1]
        samples = rays[rows, columns] * depths[:, None]
    else:
        rays = None
        samples = np.asarray([frame.deproject(x+x0, y+y0, float(z))
                              for x, y, z in zip(columns, rows, depths)])
    if samples.shape != (len(component), 3) or not np.isfinite(samples).all():
        return SurfaceResult("unknown", count, 0, (), len(component), reason="invalid_deprojection")
    delta = samples - center
    inside = (np.abs(delta[:, 2]) <= depth_band) & (np.sum(delta*delta, axis=1) <= radius*radius)
    points = {component[index]: tuple(float(value) for value in samples[index]) for index in np.flatnonzero(inside)}

    best = []
    best_area = 0.
    best_qualifies = False
    for group in _components(points, depth, max_depth_jump):
        support_depths = depth[tuple(np.asarray(group).T)].astype(float)
        area = float(support_depths@support_depths / (intrinsics.fx*intrinsics.fy))
        qualifies = len(group) >= min_support_pixels and area >= (min_support_area_m2 or 0.)
        if (qualifies, len(group), area) > (best_qualifies, len(best), best_area):
            best, best_area, best_qualifies = group, area, qualifies
    if best:
        return SurfaceResult("contact" if best_qualifies else "unknown", count, len(best),
                             tuple(points[pixel] for pixel in sorted(best)), len(component), best_area,
                             "supported_contact" if best_qualifies else "insufficient_contact_support")

    unobserved = part.copy()
    unobserved[rows, columns] = False
    relevant = unobserved.any() and (rays is None or _target_on_rays(rays[unobserved], center, radius, depth_band).any())
    return SurfaceResult("unknown" if relevant else "clear", count, 0, (), len(component),
                         reason="unobserved_target_region" if relevant else "observed_separation")
