"""Coordinate conversions in a right-handed frame with elevation above the xy plane."""

from math import atan2, cos, hypot, isfinite, sin

Point3D = tuple[float, float, float]


def range_rate(displacement_m: Point3D, relative_velocity_m_s: Point3D) -> float:
    """Return the signed time derivative of separation (positive when receding)."""
    distance = hypot(*displacement_m)
    if distance == 0 or not all(isfinite(v) for v in (*displacement_m, *relative_velocity_m_s)):
        raise ValueError("Range rate requires finite vectors and nonzero separation")
    return sum((d / distance) * v for d, v in zip(displacement_m, relative_velocity_m_s, strict=True))


def relative_snr(rcs_m2: float, range_m: float) -> float:
    """Return the linear SNR factor before applying any instrument calibration."""
    if not isfinite(range_m) or range_m <= 0 or not isfinite(rcs_m2) or rcs_m2 < 0:
        raise ValueError("Relative SNR requires finite positive range and nonnegative RCS")
    return rcs_m2 / range_m**4


def cartesian_to_spherical(point: Point3D, origin: Point3D) -> Point3D:
    """Return distance in metres and azimuth and elevation in radians."""
    dx, dy, dz = (p - o for p, o in zip(point, origin, strict=True))
    if not all(isfinite(v) for v in (dx, dy, dz)):
        raise ValueError("Coordinates must be finite")
    horizontal = hypot(dx, dy)
    # Azimuth on the vertical axis and both angles at the origin default to zero.
    return (
        hypot(horizontal, dz),
        atan2(dy, dx) if horizontal else 0.0,
        atan2(dz, horizontal) if horizontal or dz else 0.0,
    )


def spherical_to_cartesian(spherical: Point3D, origin: Point3D) -> Point3D:
    """Convert (distance in metres, azimuth, elevation) to an absolute position."""
    distance, azimuth, elevation = spherical
    if not all(isfinite(v) for v in (*spherical, *origin)) or distance < 0:
        raise ValueError("Coordinates must be finite and distance must be nonnegative")
    horizontal = distance * cos(elevation)
    return (
        origin[0] + horizontal * cos(azimuth),
        origin[1] + horizontal * sin(azimuth),
        origin[2] + distance * sin(elevation),
    )
