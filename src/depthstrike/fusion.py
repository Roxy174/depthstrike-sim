"""Conservative surface-depth fusion, never inferred world landmarks."""
from dataclasses import dataclass

import numpy as np

from .config import AppConfig
from .masks import person_mask_2d
from .spatial import project
from .types import Intrinsics, Joint3D, Landmark, RGBDFrame, SkeletonFrame, vector3


MIN_WRIST_SUPPORT = 6
WRIST_SUPPORT_TOLERANCE_M = .04
MAX_WRIST_SUPPORT_OFFSET_PX = 2.


def deproject_pixel(u: float, v: float, z: float, intrinsics: Intrinsics) -> np.ndarray:
    i = intrinsics
    if i.distortion_model in ("none", "pinhole_approximation"):
        if any(abs(x) > 1e-12 for x in i.distortion):
            raise ValueError("Nonzero distortion declared with a pinhole model")
        x, y = (u-i.cx)/i.fx, (v-i.cy)/i.fy
    elif i.distortion_model == "brown_conrady":
        if len(i.distortion) not in (4, 5, 8):
            raise ValueError("Unsupported Brown-Conrady distortion coefficients")
        import cv2
        camera = np.array([[i.fx, 0, i.cx], [0, i.fy, i.cy], [0, 0, 1.]])
        x, y = cv2.undistortPoints(np.array([[[u, v]]], dtype=float), camera,
                                  np.asarray(i.distortion)).reshape(2)
    else:
        raise ValueError(f"Unsupported distortion model: {i.distortion_model}")
    return vector3((x*z, y*z, z))


def _deproject(frame, u, v, z):
    return frame.deproject(u, v, z) if frame.deproject else deproject_pixel(u, v, z, frame.intrinsics)


def _hand_depth(frame, config, mask, wrist, points):
    """Require two distinct nearby hand landmarks with coherent current depth."""
    if len(points) != 2:
        return None
    height, width = frame.depth_m.shape
    threshold = config.segmentation_threshold or config.confidence_threshold
    wrist_x, wrist_y = wrist
    samples = []
    for point in points:
        if (point is None or not max(.70, config.confidence_threshold) <= point.confidence <= 1.
                or not (0 <= point.u < 1 and 0 <= point.v < 1)):
            return None
        x, y = min(round(point.u*width), width-1), min(round(point.v*height), height-1)
        if np.hypot(x-wrist_x, y-wrist_y) > .12*min(width, height):
            return None
        depth = float(frame.depth_m[y, x])
        if not (config.min_depth_m <= depth <= config.max_depth_m
                and np.isfinite(mask[y, x]) and mask[y, x] >= threshold):
            return None
        roi = np.s_[max(0, y-1):y+2, max(0, x-1):x+2]
        area = frame.depth_m[roi]
        supported = (np.isfinite(mask[roi]) & (mask[roi] >= threshold)
                     & (area >= config.min_depth_m) & (area <= config.max_depth_m)
                     & (np.abs(area-depth) <= WRIST_SUPPORT_TOLERANCE_M + 1e-7))
        votes = area[supported]
        if votes.size < 5:
            return None
        samples.append((x, y, float(np.median(votes))))
    (x1, y1, z1), (x2, y2, z2) = samples
    if np.hypot(x1-x2, y1-y2) < 3 or abs(z1-z2) > WRIST_SUPPORT_TOLERANCE_M:
        return None
    return (z1+z2)/2


def wrist_supported_by_palm(wrist, joint, palm, frame, config, mask):
    """Confirm that two current palm regions agree with the candidate wrist surface."""
    mask = person_mask_2d(mask, frame.depth_m.shape)
    if mask is None:
        return False
    height, width = frame.depth_m.shape
    center = min(round(wrist.u * width), width - 1), min(round(wrist.v * height), height - 1)
    depth = _hand_depth(frame, config, mask, center, palm)
    return depth is not None and abs(depth - joint.position[2]) <= .10


def _wrist_component(patch, supported, center, z):
    """Select an actual nearby pixel from a four-connected foreground component."""
    cy, cx = center
    subset = supported & (np.abs(patch-z) <= WRIST_SUPPORT_TOLERANCE_M + 1e-7)
    remaining = set(map(tuple, np.argwhere(subset).tolist()))
    winner = None
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        component = [start]
        for y, x in component:
            for neighbor in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.append(neighbor)
        if len(component) < MIN_WRIST_SUPPORT:
            continue
        rank = min(((y-cy)**2+(x-cx)**2, y, x) for y, x in component)
        if rank[0] <= MAX_WRIST_SUPPORT_OFFSET_PX**2 and (winner is None or rank < winner[0]):
            winner = (rank, len(component))
    if winner is None:
        return None
    (_, y, x), size = winner
    return x, y, float(patch[y, x]), .8*size/patch.size


def recover_approaching_wrist(frame, config, wrist, mask, history):
    """Search measured foreground near one missing wrist after a verified approach."""
    if len(history) != 2 or wrist is None or not .90 <= wrist.confidence <= 1.:
        return None
    if not (0 <= wrist.u < 1 and 0 <= wrist.v < 1):
        return None
    mask = person_mask_2d(mask, frame.depth_m.shape)
    if mask is None:
        return None
    (earlier_id, earlier_time, earlier), (last_id, last_time, last) = history
    dt, age = last_time - earlier_time, frame.timestamp_s - last_time
    if earlier_id + 1 != last_id or last_id + 1 != frame.frame_id or not (.015 <= dt <= .065 and .015 <= age <= .06):
        return None
    velocity = (last - earlier) / dt
    if velocity[2] >= -.65 or np.linalg.norm(velocity) > 6.:
        return None
    predicted = last + age * velocity
    z = predicted[2]
    if not config.min_depth_m - .05 <= z <= config.max_depth_m:
        return None
    i = frame.intrinsics
    x, y = min(round(wrist.u * i.width), i.width - 1), min(round(wrist.v * i.height), i.height - 1)
    center = frame.depth_m[y, x]
    if np.isfinite(center) and center > 0:
        return None
    radius = min(12, round(.020 * min(i.fx, i.fy) / max(z, config.min_depth_m)))
    x0, y0 = max(0, x - radius), max(0, y - radius)
    roi = np.s_[y0:y+radius+1, x0:x+radius+1]
    patch = frame.depth_m[roi]
    yy, xx = np.indices(patch.shape)
    distance = (xx + x0 - x)**2 + (yy + y0 - y)**2
    threshold = config.segmentation_threshold or config.confidence_threshold
    plausible = ((patch >= config.min_depth_m) & (patch <= config.max_depth_m) & (mask[roi] >= threshold)
                 & (distance <= radius**2) & (np.abs(patch - z) <= .06) & (patch < last[2] - .02))
    import cv2

    _, labels, sizes, _ = cv2.connectedComponentsWithStats(plausible.astype(np.uint8), connectivity=4)
    components = np.flatnonzero(sizes[1:, cv2.CC_STAT_AREA] >= 16) + 1
    if len(components) != 1:
        return None
    surface = labels == components[0]
    sy, sx = np.unravel_index(np.argmin(np.where(surface, distance, np.inf)), patch.shape)
    if np.count_nonzero(surface[max(0, sy-1):sy+2, max(0, sx-1):sx+2]) < 4:
        return None
    point = _deproject(frame, x0 + sx, y0 + sy, float(patch[sy, sx]))
    if np.linalg.norm(point - predicted) > .10:
        return None
    return Joint3D(point, wrist.confidence, provenance="depth_patch", depth_quality=.60)


def nearby_wrist_depth(frame, config, wrist, mask, reference_m):
    """Return the depth of one supported nearby surface, without locating the wrist itself."""
    mask = person_mask_2d(mask, frame.depth_m.shape)
    if mask is None:
        return None
    i = frame.intrinsics
    x, y = min(round(wrist.u * i.width), i.width - 1), min(round(wrist.v * i.height), i.height - 1)
    if frame.depth_m[y, x] > 0:
        return None
    radius = min(12, round(.020 * min(i.fx, i.fy) / reference_m))
    x0, y0 = max(x - radius, 0), max(y - radius, 0)
    region = np.s_[y0:y+radius+1, x0:x+radius+1]
    depth = frame.depth_m[region]
    yy, xx = np.indices(depth.shape)
    distance_sq = (xx + x0 - x)**2 + (yy + y0 - y)**2
    threshold = config.segmentation_threshold or config.confidence_threshold
    support = ((mask[region] >= threshold) & (depth >= config.min_depth_m) & (depth <= config.max_depth_m)
               & (np.abs(depth - reference_m) <= .06) & (distance_sq <= radius**2))
    import cv2

    _, labels, areas, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), connectivity=4)
    eligible = np.flatnonzero(areas[1:, cv2.CC_STAT_AREA] >= 16) + 1
    if len(eligible) != 1:
        return None
    component = labels == eligible[0]
    nearest = distance_sq[component].min()
    if nearest > 25:
        return None
    shell = depth[component & (distance_sq <= nearest + 12)]
    return float(np.median(shell)) if shell.size >= 4 and np.ptp(shell) <= .045 else None


@dataclass(frozen=True)
class _ForearmSurface:
    depth_m: float
    distance_px: float
    pixels: int
    sections: tuple[float, ...]

    @property
    def supported_sections(self):
        return sum(ratio >= .35 for ratio in self.sections)


def _forearm_sections(frame, foreground, elbow, wrist):
    centers = elbow + np.array([.25, .40, .55, .70, .85])[:, None] * (wrist - elbow)
    pixels = np.round(project(centers, frame.intrinsics)).astype(int)
    if np.min(np.linalg.norm(np.diff(pixels, axis=0), axis=1)) < 3.:
        return None
    sections = []
    h, w = frame.depth_m.shape
    for point, (x, y) in zip(centers, pixels):
        if not (0 <= x < w and 0 <= y < h):
            return None
        region = np.s_[max(0, y-6):min(h, y+7), max(0, x-6):min(w, x+7)]
        depth = frame.depth_m[region]
        if depth.size < 100:
            return None
        votes = foreground[region] & (np.abs(depth - point[2]) <= .036)
        sections.append(float(votes.mean()))
    return tuple(sections)


def forearm_wrist_depth(frame, config, wrist, elbow, mask):
    """Find a current wrist-region depth supported by the forearm for display guidance."""
    mask = person_mask_2d(mask, frame.depth_m.shape)
    if mask is None:
        return None
    import cv2

    h, w = frame.depth_m.shape
    x, y = min(w-1, round(wrist.u*w)), min(h-1, round(wrist.v*h))
    threshold = config.segmentation_threshold or config.confidence_threshold
    support = ((mask >= threshold) & (frame.depth_m >= config.min_depth_m)
               & (frame.depth_m <= config.max_depth_m))
    y0, x0 = max(0, y-8), max(0, x-8)
    region = np.s_[y0:y+9, x0:x+9]
    depth = frame.depth_m[region]
    selected = support[region]
    values = np.sort(depth[selected])
    if values.size < 18:
        return None
    candidates = []
    for group in np.split(values, np.flatnonzero(np.diff(values) > .065) + 1):
        if group.size < 6:
            continue
        layer = selected & (np.abs(depth - np.median(group)) <= .026)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(layer.astype(np.uint8), connectivity=4)
        for label in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 6) + 1:
            pixels = np.argwhere(labels == label)
            distance = np.linalg.norm(pixels - (y-y0, x-x0), axis=1)
            nearest = int(np.argmin(distance))
            if distance[nearest] > 9.:
                continue
            py, px = pixels[nearest]
            z = float(depth[py, px])
            position = _deproject(frame, x0+px, y0+py, z)
            if not .10 <= np.linalg.norm(position - elbow) <= .48:
                continue
            sections = _forearm_sections(frame, support, elbow, position)
            if sections is not None:
                candidates.append(_ForearmSurface(z, float(distance[nearest]), len(pixels), sections))
    strong = [value for value in candidates if value.distance_px <= 6. and value.pixels >= 12
              and value.supported_sections == 5 and sum(value.sections) >= 3.8]
    if len(strong) != 1:
        return None
    best = strong[0]
    alternatives = [value for value in candidates if abs(value.depth_m - best.depth_m) >= .10]
    if not alternatives or any(value.supported_sections > 1 or sum(value.sections) >= 1.5 for value in alternatives):
        return None
    if any(value is not best and abs(value.depth_m - best.depth_m) < .10 and value.distance_px <= 6.
           and value.supported_sections >= 3 for value in candidates):
        return None
    return best.depth_m


def _wrist_depth_correction(landmark, frame, config, mask, wrist, roi, supported, *, previous, hand_points):
    x, y = wrist
    row, col = roi[0].start, roi[1].start
    patch = frame.depth_m[roi]
    center = y-row, x-col
    center_depth = float(patch[center])
    center_supported = supported[center]
    if np.isfinite(center_depth) and center_depth > 0:
        if center_depth < config.min_depth_m:
            return Joint3D(None, invalid_reason="below_depth_range")
        if center_depth > config.max_depth_m:
            return Joint3D(None, invalid_reason="above_depth_range")
    if landmark.confidence < .70:
        return None
    hand_depth = _hand_depth(frame, config, mask, wrist, hand_points)
    if hand_depth is not None and (not center_supported or abs(center_depth-hand_depth) > .10):
        sample = _wrist_component(patch, supported, center, hand_depth)
        if sample is not None:
            sx, sy, z, quality = sample
            return Joint3D(_deproject(frame, col+sx, row+sy, z), landmark.confidence,
                           provenance="hand_surface", depth_quality=quality)
        if not center_supported or abs(center_depth-hand_depth) > .18:
            return Joint3D(None, invalid_reason="wrist_surface_ambiguous")
    if (not center_supported and hand_depth is None and config.depth_recovery_s > 0
            and previous is not None and previous.provenance == "observed" and previous.is_observed):
        sample = _wrist_component(patch, supported, center, previous.position[2])
        if sample is not None:
            sx, sy, z, quality = sample
            position = _deproject(frame, col+sx, row+sy, z)
            if np.linalg.norm(position-previous.position) <= config.depth_max_spread_m:
                return Joint3D(position, landmark.confidence, provenance="depth_patch", depth_quality=quality)
    return None


def estimate_joint(landmark: Landmark, frame: RGBDFrame, config: AppConfig, *, mask=None, previous=None,
                   wrist_surface=False, hand_points=()) -> Joint3D:
    if (not np.isfinite(landmark.confidence)
            or not config.confidence_threshold <= landmark.confidence <= 1):
        return Joint3D(None, invalid_reason="low_confidence")
    if (not np.isfinite((landmark.u, landmark.v)).all()
            or not (0 <= landmark.u < 1 and 0 <= landmark.v < 1)):
        return Joint3D(None, invalid_reason="out_of_frame")
    i = frame.intrinsics
    u, v = landmark.u*i.width, landmark.v*i.height
    x, y = min(round(u), i.width-1), min(round(v), i.height-1)
    center_depth = float(frame.depth_m[y, x])
    center_valid = np.isfinite(center_depth) and config.min_depth_m <= center_depth <= config.max_depth_m
    if not center_valid and config.fusion_mode == "conservative":
        return Joint3D(None, invalid_reason="invalid_depth")
    r = config.depth_window_px // 2
    row, col = max(0, y-r), max(0, x-r)
    roi = np.s_[row:min(i.height, y+r+1), col:min(i.width, x+r+1)]
    patch = frame.depth_m[roi]
    supported = np.isfinite(patch) & (patch >= config.min_depth_m) & (patch <= config.max_depth_m)
    minimum = patch.size * config.depth_min_valid_ratio
    small_surface = None
    if config.fusion_mode == "masked":
        mask = person_mask_2d(mask, frame.depth_m.shape)
        if mask is None:
            return Joint3D(None, invalid_reason="missing_mask")
        local_mask = np.asarray(mask)[roi]
        mask_threshold = config.segmentation_threshold or config.confidence_threshold
        person_support = np.isfinite(local_mask) & (local_mask >= mask_threshold)
        supported &= person_support
        if wrist_surface and config.wrist_surface_recovery:
            corrected = _wrist_depth_correction(landmark, frame, config, mask, (x, y), roi, supported,
                                                previous=previous, hand_points=hand_points)
            if corrected is not None:
                return corrected
            if center_valid and not person_support[y-row, x-col]:
                return Joint3D(None, invalid_reason="outside_person")
        if wrist_surface and r >= 1 and landmark.confidence >= .70 and supported[y-row, x-col]:
            # Accept a narrow measured wrist when the immediate pixels support the center.
            iy, ix = y-row, x-col
            core = np.s_[max(0, iy-1):iy+2, max(0, ix-1):ix+2]
            values = patch[core][supported[core]]
            values = values[np.abs(values - center_depth) <= .04]
            if values.size >= 7:
                small_surface = values
        if np.count_nonzero(person_support) < minimum and small_surface is None:
            return Joint3D(None, invalid_reason="outside_person")
    valid = patch[supported]
    if valid.size < minimum and small_surface is None:
        return Joint3D(None, invalid_reason="insufficient_depth")
    if center_valid and config.depth_surface_mode == 'center_cluster':
        # A valid hand surface can dominate the patch while a minority of
        # pixels fall on the torso/background. Require a measured majority
        # near the center depth, rather than rejecting every mixed edge.
        valid = valid[np.abs(valid-center_depth) <= config.depth_max_spread_m]
    if valid.size < minimum:
        if small_surface is None:
            return Joint3D(None, invalid_reason="depth_discontinuity")
        valid = small_surface
    if np.ptp(np.quantile(valid, [.1, .9])) > config.depth_max_spread_m:
        return Joint3D(None, invalid_reason="depth_discontinuity")
    z = float(np.median(valid))
    if center_valid and abs(z-center_depth) > config.depth_max_spread_m:
        return Joint3D(None, invalid_reason="depth_discontinuity")
    if not center_valid and (previous is None or previous.provenance != "observed" or not previous.is_observed
            or abs(z-previous.position[2]) > config.depth_max_spread_m):
        return Joint3D(None, invalid_reason="invalid_depth")
    position = _deproject(frame, u, v, z)
    if not center_valid and np.linalg.norm(position-previous.position) > config.depth_max_spread_m:
        return Joint3D(None, invalid_reason="invalid_depth")
    quality = valid.size/patch.size * (1 - min(1., float(np.std(valid))/config.depth_max_spread_m))
    return Joint3D(position, landmark.confidence, provenance="observed" if center_valid else "depth_patch",
                   depth_quality=float(quality) * (1. if center_valid else .8))


def estimate_fist_center(knuckles, frame: RGBDFrame, config: AppConfig, *, mask=None) -> Joint3D:
    """Estimate a contact point from current sensor depth at the finger bases."""
    if len(knuckles) != 4:
        return Joint3D(None, invalid_reason="missing_knuckles")
    i = frame.intrinsics
    samples = []
    used_pixels = set()
    for point in knuckles:
        joint = estimate_joint(point, frame, config, mask=mask)
        if not joint.is_observed:
            continue
        pixel = (min(round(point.u * i.width), i.width - 1), min(round(point.v * i.height), i.height - 1))
        if pixel in used_pixels:
            continue
        used_pixels.add(pixel)
        samples.append((point, joint))
    if len(samples) < 3:
        return Joint3D(None, invalid_reason="insufficient_fist_depth")
    median_depth = np.median([joint.position[2] for _, joint in samples])
    support = [(point, joint) for point, joint in samples if abs(joint.position[2] - median_depth) <= .035]
    if len(support) < 3:
        return Joint3D(None, invalid_reason="fist_depth_conflict")
    positions = np.stack([joint.position for _, joint in support])
    extent = float(np.max(np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)))
    if not .012 <= extent <= .17:
        return Joint3D(None, invalid_reason="fist_surface_geometry")
    u, v = np.median([(point.u, point.v) for point, _ in support], axis=0)
    depth = float(np.median(positions[:, 2]))
    quality = len(support) / 4 * min(joint.depth_quality for _, joint in support)
    return Joint3D(_deproject(frame, u * i.width, v * i.height, depth),
                   min(joint.confidence for _, joint in support),
                   provenance="hand_surface", depth_quality=quality)


def fuse_skeleton(frame: RGBDFrame, landmarks: dict[str, Landmark], config: AppConfig, *,
                  mask=None, previous=None, depth_anchors=None, wrist_hand_points=None) -> SkeletonFrame:
    history = previous.joints if (previous is not None and
        0 < frame.timestamp_s-previous.timestamp_s <= config.max_track_gap_s) else {}
    joints = {}
    for name, point in landmarks.items():
        wrist = config.intercept_stable_upper_body and name.endswith("_wrist")
        hand_points = ()
        reference = history.get(name)
        if wrist and config.wrist_surface_recovery:
            if wrist_hand_points is None:
                side = name.split("_", 1)[0]
                hand_points = tuple(landmarks.get(f"{side}_{finger}") for finger in ("index", "pinky"))
            else:
                hand_points = wrist_hand_points.get(name, ())
            if reference is not None and frame.timestamp_s-previous.timestamp_s > config.depth_recovery_s+1e-9:
                reference = None
        anchor = (depth_anchors or {}).get(name)
        if anchor is not None and config.depth_recovery_s > 0:
            t, joint = anchor
            if (0 < frame.timestamp_s-t <= min(config.depth_recovery_s, config.max_track_gap_s)+1e-9
                    and joint.provenance == 'observed' and joint.is_observed
                    and joint.confidence >= config.confidence_threshold):
                reference = joint
        joints[name] = estimate_joint(point, frame, config, mask=mask, previous=reference,
                                      wrist_surface=wrist, hand_points=hand_points)
    return SkeletonFrame(frame.frame_id, frame.timestamp_s, joints)
