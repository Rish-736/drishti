"""Frame, rotation and time conventions for DRISHTI. One definition, stated once.

Nearly every silent error in an inertial pipeline is a convention mismatch that
produces plausible numbers. These are fixed here and nowhere else.

**Navigation frame** is North-East-Down. Down is positive, so an aircraft
climbing has a *negative* `d` coordinate, and gravity points along `+d`:

    GRAVITY_NED = [0, 0, +9.80665] m/s^2

**Body frame** is forward-right-down, fixed to the airframe.

**Quaternions are scalar-first**, `q = [w, x, y, z]`, and rotate body vectors
into the navigation frame. SciPy, Eigen and ROS are scalar-*last*. Nothing in
this package crosses that boundary; if a conversion is ever needed, do it in
one place and test it, because the two orderings cannot be distinguished by
inspection and a swapped quaternion still produces a valid-looking rotation.

**Accelerometers measure specific force**, not acceleration. At level rest the
reading is `[0, 0, -9.80665]`, pointing *up*, because the airframe is being
pushed up off the ground. Navigation acceleration is recovered as

    a_ned = R(q) @ f_body + GRAVITY_NED

so a stationary vehicle gives `a_ned == 0`. Getting this sign wrong yields a
19.6 m/s^2 bias that integrates into a kilometre of error in half a minute.

**Time is integer microseconds** on a single monotonic origin, converted to
seconds exactly once, where an integration interval is computed. Floating
seconds accumulated across a long flight lose resolution precisely where
interval arithmetic needs it.
"""
import math

import numpy as np

G_MPS2 = 9.80665
GRAVITY_NED = np.array([0.0, 0.0, G_MPS2])
GRAVITY_NED.setflags(write=False)

IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0])
IDENTITY_QUAT.setflags(write=False)

# WGS-84, used only for the small-area tangent plane below.
_WGS84_A = 6378137.0
_WGS84_E2 = 6.69437999014e-3

# Beyond this the flat-Earth tangent approximation is no longer honest.
MAX_TANGENT_RANGE_M = 50_000.0


def as_vector(values, size, name):
    """Return a finite, read-only float64 copy of a fixed-length vector.

    The result must own its buffer. `reshape` returns a *view*, and clearing
    the write flag on a view leaves the base array writable, so the value
    could still be changed through `array.base` -- read-only in appearance
    only. `.copy()` gives an array with no base to reach through.
    """
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size != size:
        raise ValueError(f"{name} must have {size} elements, got {flat.size}")
    if not np.isfinite(flat).all():
        raise ValueError(f"{name} must be finite, got {flat!r}")
    array = flat.copy()
    array.setflags(write=False)
    return array


def quat_normalize(q):
    """Unit-length quaternion with a non-negative scalar part.

    `q` and `-q` are the same rotation. Fixing the sign makes quaternions
    comparable and keeps a stored attitude from flipping sign between samples,
    which would otherwise look like a 360-degree slew.
    """
    q = np.array(q, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError(f"quaternion must have 4 elements, got {q.size}")
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"quaternion is not invertible, norm {norm}")
    q = (q / norm).copy()          # owns its buffer; see as_vector
    if q[0] < 0:
        q = -q
    q.setflags(write=False)
    return q


def quat_multiply(a, b):
    """Hamilton product. Applying `a` then `b` to a vector is `quat_multiply(b, a)`."""
    aw, ax, ay, az = np.asarray(a, dtype=np.float64).reshape(4)
    bw, bx, by, bz = np.asarray(b, dtype=np.float64).reshape(4)
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_conjugate(q):
    """Inverse rotation, for a unit quaternion."""
    w, x, y, z = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([w, -x, -y, -z])


def quat_to_rotation(q):
    """Rotation matrix `R` taking body vectors to navigation vectors."""
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotation_to_quat(R):
    """Scalar-first quaternion from a rotation matrix, by Shepperd's method.

    The branch is chosen on the largest diagonal term so that the divisor is
    never small. The naive formula loses all precision near a 180-degree
    rotation, where the scalar part approaches zero.
    """
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    return quat_normalize(q)


def quat_integrate(q, angular_rate_body, dt):
    """Advance attitude by a body-frame angular rate over `dt` seconds.

    Uses the exact exponential map rather than the first-order update
    `q + 0.5*q*omega*dt`. The first-order form leaves the quaternion slightly
    off the unit sphere every step, and renormalising hides a real angle error
    that grows with rotation rate.
    """
    omega = np.asarray(angular_rate_body, dtype=np.float64).reshape(3)
    if not np.isfinite(omega).all() or not math.isfinite(dt):
        raise ValueError("angular rate and interval must be finite")
    angle = float(np.linalg.norm(omega)) * dt
    if angle < 1e-12:
        return quat_normalize(q)
    axis = omega / np.linalg.norm(omega)
    half = angle / 2
    delta = np.concatenate(([math.cos(half)], axis * math.sin(half)))
    return quat_normalize(quat_multiply(q, delta))


def quat_angle_between(a, b):
    """Smallest rotation angle between two attitudes, in radians.

    Computed from the relative rotation as `2*atan2(|vector|, |scalar|)`
    rather than `2*acos(|dot|)`. Near zero angle the dot product is within
    rounding of 1, where `acos` loses half the available digits: the arccos
    form bottoms out around 3e-8 rad and reports a nonzero angle between a
    quaternion and itself. The `atan2` form stays accurate to full precision,
    which matters because small attitude errors are the quantity of interest.
    """
    relative = quat_multiply(quat_conjugate(quat_normalize(a)), quat_normalize(b))
    scalar = abs(float(relative[0]))
    vector = float(np.linalg.norm(relative[1:]))
    return 2.0 * math.atan2(vector, scalar)


def specific_force_to_nav(q, specific_force_body):
    """Navigation-frame acceleration from an accelerometer reading.

    `a_ned = R(q) @ f_body + GRAVITY_NED`. At level rest this returns zero.
    """
    f = np.asarray(specific_force_body, dtype=np.float64).reshape(3)
    return quat_to_rotation(q) @ f + GRAVITY_NED


def nav_to_specific_force(q, acceleration_ned):
    """The accelerometer reading an aircraft with this motion would produce."""
    a = np.asarray(acceleration_ned, dtype=np.float64).reshape(3)
    return quat_to_rotation(q).T @ (a - GRAVITY_NED)


def quat_to_euler(q):
    """Roll, pitch and yaw in radians, in the aerospace 3-2-1 sequence.

    Euler angles are for display and for comparison against autopilot logs.
    They are never used for computation here: they are singular at +-90 degrees
    of pitch, where yaw and roll stop being separable.
    """
    w, x, y, z = quat_normalize(q)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sin_pitch = 2 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sin_pitch) if abs(sin_pitch) >= 1 else math.asin(sin_pitch)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def euler_to_quat(roll, pitch, yaw):
    """Inverse of `quat_to_euler`, same 3-2-1 sequence."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return quat_normalize([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


class LocalTangent:
    """Flat-Earth North-East-Down plane anchored at one geodetic origin.

    The origin is fixed when the object is built and never moves. A detector
    whose coordinate origin tracks the GNSS it is checking would be measuring
    that GNSS against itself, so this is deliberately immutable.

    Valid for short ranges only; `to_ned` refuses points beyond
    `MAX_TANGENT_RANGE_M` rather than returning a quietly wrong answer.
    """

    __slots__ = ("latitude_deg", "longitude_deg", "altitude_m",
                 "_metres_per_deg_north", "_metres_per_deg_east")

    def __init__(self, latitude_deg, longitude_deg, altitude_m=0.0):
        if not all(math.isfinite(v) for v in (latitude_deg, longitude_deg, altitude_m)):
            raise ValueError("origin must be finite")
        if not -90.0 <= latitude_deg <= 90.0 or not -180.0 <= longitude_deg <= 180.0:
            raise ValueError(f"origin out of range: {latitude_deg}, {longitude_deg}")
        object.__setattr__(self, "latitude_deg", float(latitude_deg))
        object.__setattr__(self, "longitude_deg", float(longitude_deg))
        object.__setattr__(self, "altitude_m", float(altitude_m))
        # Local radii of curvature, so the scale is right for this latitude
        # rather than the 111,320 m/deg constant that is only correct near 45N.
        phi = math.radians(latitude_deg)
        denominator = 1 - _WGS84_E2 * math.sin(phi) ** 2
        meridian = _WGS84_A * (1 - _WGS84_E2) / denominator ** 1.5
        normal = _WGS84_A / math.sqrt(denominator)
        object.__setattr__(self, "_metres_per_deg_north", math.radians(meridian))
        object.__setattr__(self, "_metres_per_deg_east",
                           math.radians(normal * math.cos(phi)))

    def __setattr__(self, name, value):
        raise AttributeError("LocalTangent is immutable; build a new one")

    def to_ned(self, latitude_deg, longitude_deg, altitude_m=0.0):
        """Position relative to the origin, in metres, down positive."""
        if not all(math.isfinite(v) for v in (latitude_deg, longitude_deg, altitude_m)):
            raise ValueError("position must be finite")
        delta_lon = (longitude_deg - self.longitude_deg + 180.0) % 360.0 - 180.0
        north = (latitude_deg - self.latitude_deg) * self._metres_per_deg_north
        east = delta_lon * self._metres_per_deg_east
        if math.hypot(north, east) > MAX_TANGENT_RANGE_M:
            raise ValueError(
                f"{math.hypot(north, east):.0f} m from the tangent origin exceeds "
                f"{MAX_TANGENT_RANGE_M:.0f} m; rebuild the plane closer to the track")
        return as_vector([north, east, self.altitude_m - altitude_m], 3, "position_ned")

    def __repr__(self):
        return (f"LocalTangent({self.latitude_deg:.7f}, {self.longitude_deg:.7f}, "
                f"{self.altitude_m:.2f})")
