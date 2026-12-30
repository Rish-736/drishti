"""Dead reckoning from inertial data alone. No GNSS enters this module.

This is the independent witness. Everything the monitor later claims about a
GNSS channel rests on a position that was produced here without ever looking
at that channel, so the only inputs accepted are `ImuSample` and `Attitude`,
and the only way a position or velocity enters is `set_state`, which the
caller must supply deliberately.

The calculation itself is short:

    a_ned = R(q) @ f_body + GRAVITY_NED

and then two integrations. Almost all of the code below is about the
conditions under which that line is allowed to run: whether an attitude
exists, how old it is, where it came from, whether the filter that produced it
reset, and whether the interval since the previous sample is short enough for
the straight line drawn between two accelerations to mean anything.

Those conditions matter more than the arithmetic. An inertial position that
keeps integrating through a stale attitude or a half-second gap still returns
a number, and the number is wrong in a way that looks like an attack.

**Attitude modes.** `MEASURED` uses the most recent attitude sample and
nothing else, so the attitude is only as fresh as the attitude stream.
`GYRO_PROPAGATED` carries the attitude forward with the gyroscope between
samples, which removes the staleness but adds the gyroscope's own drift. Both
are provided because they fail differently, and comparing them is informative.

**Provenance.** An attitude from a filter that fused GNSS is not independent
of the GNSS under test. Using it is circular. `allow_gnss_aided_attitude`
exists because recorded ArduPilot logs carry exactly that kind of attitude and
a replay has nothing else, but it must be requested in writing and every state
it produces is marked.

**Error growth.** Inertial error grows without bound. That is not a defect
here, it is the property that makes the comparison work: GNSS error is bounded
but forgeable, inertial error is unbounded but cannot be forged remotely. The
monitor's job is to use the inertial estimate before its own drift dominates,
which is why `steps_since_init` and `seconds_since_init` are reported.
"""
import enum
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from navcore.events import (MICROSECONDS, Attitude, AttitudeSource, ImuSample,
                            Quality, assert_detector_safe, interval_s)
from navcore.frames import (as_vector, quat_integrate, quat_normalize,
                            specific_force_to_nav)

#: Oldest attitude that may still be used, in microseconds. The recorded logs
#: carry attitude at 10 Hz, so 0.25 s tolerates two missed samples. Beyond
#: that the aircraft may have rotated measurably since the attitude was true,
#: and the rotation error enters the position as a gravity leak of
#: g*sin(error), which is 0.171 m/s^2 for one degree.
DEFAULT_MAX_ATTITUDE_AGE_US = 250_000

#: Longest interval that may be integrated in one step. The recorded logs
#: carry inertial data at 25 Hz, so 0.25 s tolerates five missed samples.
#: Past that the straight line this code draws between two accelerations is
#: not supported by the data, and the honest answer is to stop and
#: reinitialise rather than to produce a confident wrong position.
DEFAULT_MAX_INTERVAL_US = 250_000


class AttitudeMode(enum.Enum):
    """How attitude is maintained between attitude samples."""
    MEASURED = "measured"                  # hold the last sample, no propagation
    GYRO_PROPAGATED = "gyro_propagated"    # integrate the gyroscope between samples


# Reason codes. A state carries every reason that applied to the step that
# produced it, so a rejected step says which condition failed rather than
# simply reporting that it is invalid.
NO_ATTITUDE = "no_attitude"
STALE_ATTITUDE = "stale_attitude"
ATTITUDE_INVALID = "attitude_invalid"
ATTITUDE_RESET = "attitude_reset"
ATTITUDE_AHEAD_OF_IMU = "attitude_ahead_of_imu"
GNSS_AIDED_ATTITUDE = "gnss_aided_attitude"
IMU_INVALID = "imu_invalid"
IMU_DEGRADED = "imu_degraded"
NOT_INITIALISED = "not_initialised"
DUPLICATE_SAMPLE = "duplicate_sample"
INTERVAL_TOO_LONG = "interval_too_long"
SINGLE_SIDED_STEP = "single_sided_step"


@dataclass(frozen=True)
class InertialState:
    """The dead-reckoned estimate after one inertial sample.

    `valid` says whether this state may be used. An invalid state still
    carries the position and velocity from the last good step, so that a
    caller which ignores the flag gets a stale answer rather than a nonsense
    one, but `reason_codes` says why it was not advanced.
    """
    t_us: int
    valid: bool
    position_ned_m: np.ndarray
    velocity_ned_m_s: np.ndarray
    acceleration_ned_mps2: np.ndarray
    q_body_to_ned_wxyz: np.ndarray
    attitude_source: AttitudeSource
    attitude_age_us: Optional[int] = None
    attitude_reset_count: Optional[int] = None
    quat_norm_error: float = 0.0
    steps_since_init: int = 0
    seconds_since_init: float = 0.0
    reason_codes: Tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "t_us", int(self.t_us))
        object.__setattr__(self, "valid", bool(self.valid))
        object.__setattr__(self, "position_ned_m",
                           as_vector(self.position_ned_m, 3, "position_ned_m"))
        object.__setattr__(self, "velocity_ned_m_s",
                           as_vector(self.velocity_ned_m_s, 3, "velocity_ned_m_s"))
        object.__setattr__(self, "acceleration_ned_mps2",
                           as_vector(self.acceleration_ned_mps2, 3, "acceleration_ned_mps2"))
        object.__setattr__(self, "q_body_to_ned_wxyz",
                           quat_normalize(self.q_body_to_ned_wxyz))
        object.__setattr__(self, "attitude_source", AttitudeSource(self.attitude_source))
        object.__setattr__(self, "reason_codes", tuple(str(c) for c in self.reason_codes))


class Strapdown3D:
    """Integrate specific force into a navigation-frame position and velocity.

    Usage is three calls: `apply_attitude` whenever an attitude arrives,
    `set_state` once to anchor position and velocity, and `apply_imu` for
    every inertial sample. `apply_imu` returns the state after that sample.

    The object keeps no history beyond what one trapezoidal step needs, so
    memory is constant regardless of flight length.
    """

    def __init__(self, mode=AttitudeMode.MEASURED, *,
                 max_attitude_age_us=DEFAULT_MAX_ATTITUDE_AGE_US,
                 max_interval_us=DEFAULT_MAX_INTERVAL_US,
                 allow_gnss_aided_attitude=False):
        self.mode = AttitudeMode(mode)
        if max_attitude_age_us <= 0 or max_interval_us <= 0:
            raise ValueError("age and interval limits must be positive microseconds")
        self.max_attitude_age_us = int(max_attitude_age_us)
        self.max_interval_us = int(max_interval_us)
        self.allow_gnss_aided_attitude = bool(allow_gnss_aided_attitude)
        self.reset()

    # ---------------------------------------------------------------- state

    def reset(self):
        """Discard everything. The object is as it was on construction."""
        self._initialised = False
        self._state_t_us = None          # time that position and velocity refer to
        self._position = np.zeros(3)
        self._velocity = np.zeros(3)
        self._init_t_us = None
        self._steps = 0

        self._anchor_t_us = None         # time of the acceleration below
        self._anchor_a = None            # navigation acceleration, for the trapezoid

        self._q = None                   # working attitude
        self._q_t_us = None              # time the working attitude refers to
        self._attitude_t_us = None       # time of the last measured attitude
        self._attitude_source = AttitudeSource.UNKNOWN
        self._reset_count = None
        self._reset_pending = False
        self._quat_norm_error = 0.0
        # Reasons that disqualify the stored attitude for as long as it is the
        # stored attitude. They are raised again on every step that would have
        # used it, because a condition reported once at arrival and never
        # again is a condition nobody sees.
        self._attitude_blocked: Tuple[str, ...] = ()

        self._last_imu_us = None
        self._prev_rate = None           # body angular rate at _last_imu_us

    @property
    def initialised(self):
        return self._initialised

    @property
    def position_ned_m(self):
        return as_vector(self._position, 3, "position_ned_m")

    @property
    def velocity_ned_m_s(self):
        return as_vector(self._velocity, 3, "velocity_ned_m_s")

    def set_state(self, t_us, position_ned_m, velocity_ned_m_s):
        """Anchor position and velocity at `t_us`.

        Dead reckoning fixes the shape of a trajectory, never its origin, so
        the origin has to come from somewhere else. In a monitor that is an
        accepted GNSS fix, which is why this is an explicit call rather than
        something the module arranges for itself: the moment inertial
        propagation starts quietly taking its own starting point from the
        channel it is checking, the comparison is no longer independent.

        Calling this does not discard the acceleration anchor. If an inertial
        sample at exactly `t_us` has already been applied, the next step is a
        full trapezoid; otherwise the next step is one-sided and says so.
        """
        t_us = int(t_us)
        if t_us < 0:
            raise ValueError("t_us must not be negative")
        self._position = np.asarray(as_vector(position_ned_m, 3, "position_ned_m"),
                                    dtype=np.float64).copy()
        self._velocity = np.asarray(as_vector(velocity_ned_m_s, 3, "velocity_ned_m_s"),
                                    dtype=np.float64).copy()
        self._state_t_us = t_us
        self._init_t_us = t_us
        self._steps = 0
        self._initialised = True

    # ------------------------------------------------------------- attitude

    def apply_attitude(self, attitude):
        """Take in an attitude sample. Returns the reason codes it raised.

        An empty tuple means the sample was accepted without remark. The
        sample is stored even when it raises a reason, so that the reason is
        reported on the inertial steps that would have used it rather than
        disappearing here.
        """
        assert_detector_safe(attitude)
        if not isinstance(attitude, Attitude):
            raise TypeError(f"expected Attitude, got {type(attitude).__name__}")
        if self._attitude_t_us is not None and attitude.t_us < self._attitude_t_us:
            raise ValueError(
                f"attitude went backwards: {self._attitude_t_us} then {attitude.t_us} us. "
                "A clock reset must be handled by the caller, not absorbed here.")

        reasons = []
        blocked = []
        if attitude.quality == Quality.INVALID:
            blocked.append(ATTITUDE_INVALID)
        if (not attitude.independent_of_gnss) and not self.allow_gnss_aided_attitude:
            blocked.append(GNSS_AIDED_ATTITUDE)
        reasons.extend(blocked)
        if self._reset_count is not None and attitude.reset_count != self._reset_count:
            # The producing filter reinitialised. The attitudes either side of
            # that boundary are not continuous, so the acceleration recorded
            # before it must not be paired with the one after it.
            self._reset_pending = True
            self._initialised = False
            self._prev_rate = None
            self._anchor_a = None
            reasons.append(ATTITUDE_RESET)

        self._attitude_blocked = tuple(blocked)
        self._reset_count = attitude.reset_count
        self._attitude_source = attitude.source
        self._attitude_t_us = attitude.t_us
        self._q = attitude.q_body_to_ned_wxyz
        self._q_t_us = attitude.t_us
        self._quat_norm_error = 0.0
        return tuple(reasons)

    # ------------------------------------------------------------- inertial

    def apply_imu(self, sample):
        """Advance the estimate by one inertial sample and return the state."""
        assert_detector_safe(sample)
        if not isinstance(sample, ImuSample):
            raise TypeError(f"expected ImuSample, got {type(sample).__name__}")
        t = sample.t_us

        if self._last_imu_us is not None:
            if t < self._last_imu_us:
                raise ValueError(
                    f"inertial sample went backwards: {self._last_imu_us} then {t} us. "
                    "Split the input at the clock reset and reinitialise.")
            if t == self._last_imu_us:
                # Delivered twice. Integrating it twice would double the
                # interval's contribution to velocity, so it is dropped.
                return self._state(t, False, (DUPLICATE_SAMPLE,))

        reasons = []
        if sample.quality == Quality.INVALID:
            # Nothing usable in this sample. The trapezoid loses its left-hand
            # acceleration, and the step after this one is one-sided.
            self._last_imu_us = t
            self._prev_rate = None
            self._anchor_a = None
            return self._state(t, False, (IMU_INVALID,))
        if sample.quality == Quality.DEGRADED:
            reasons.append(IMU_DEGRADED)

        attitude_reasons, attitude_age = self._prepare_attitude(
            t, np.asarray(sample.angular_rate_body_radps, dtype=np.float64))
        reasons.extend(attitude_reasons)
        if self._q is None or any(r in reasons for r in
                                  (NO_ATTITUDE, STALE_ATTITUDE, ATTITUDE_INVALID,
                                   GNSS_AIDED_ATTITUDE, ATTITUDE_AHEAD_OF_IMU, ATTITUDE_RESET)):
            self._last_imu_us = t
            self._prev_rate = np.asarray(sample.angular_rate_body_radps, dtype=np.float64)
            self._anchor_a = None
            return self._state(t, False, tuple(reasons), attitude_age)

        acceleration = specific_force_to_nav(self._q, sample.specific_force_body_mps2)

        if not self._initialised:
            reasons.append(NOT_INITIALISED)
            self._remember(t, sample, acceleration)
            return self._state(t, False, tuple(reasons), attitude_age)

        elapsed_us = t - self._state_t_us
        if elapsed_us < 0:
            return self._state(t, False, ("state_ahead_of_imu",), attitude_age)
        if elapsed_us == 0:
            # The state was anchored at or after this sample; there is no
            # interval to integrate yet.
            self._remember(t, sample, acceleration)
            return self._state(t, True, tuple(reasons), attitude_age)
        if elapsed_us > self.max_interval_us:
            # Too much unobserved motion. Continuing would produce a confident
            # position with no data behind it, so the estimate is withdrawn
            # and the caller must anchor it again.
            self._initialised = False
            reasons.append(INTERVAL_TOO_LONG)
            self._remember(t, sample, acceleration)
            return self._state(t, False, tuple(reasons), attitude_age)

        dt = interval_s(self._state_t_us, t)
        if self._anchor_a is not None and self._anchor_t_us == self._state_t_us:
            a0 = self._anchor_a
        else:
            # No acceleration at the left edge of this interval, so the
            # interval is treated as having constant acceleration. The error
            # is order dt^2 and occurs once, not per step.
            a0 = acceleration
            reasons.append(SINGLE_SIDED_STEP)

        # Acceleration is modelled as a straight line across the interval.
        # Velocity is then the trapezoid, and position is the exact integral
        # of that same straight line, so the two are consistent with one
        # another rather than with two different models of the interval.
        self._position = (self._position + self._velocity * dt
                          + (dt * dt / 6.0) * (2.0 * a0 + acceleration))
        self._velocity = self._velocity + 0.5 * (a0 + acceleration) * dt
        self._state_t_us = t
        self._steps += 1

        self._remember(t, sample, acceleration)
        return self._state(t, True, tuple(reasons), attitude_age)

    # -------------------------------------------------------------- helpers

    def _prepare_attitude(self, t_us, angular_rate):
        """Bring the working attitude up to `t_us`. Returns reasons and age."""
        if self._q is None:
            return [NO_ATTITUDE], None

        age = t_us - self._attitude_t_us
        reasons = list(self._attitude_blocked)
        if age < 0:
            return reasons + [ATTITUDE_AHEAD_OF_IMU], None
        if self._reset_pending:
            reasons.append(ATTITUDE_RESET)
            self._reset_pending = False

        if self.mode is AttitudeMode.MEASURED:
            # The attitude is only as fresh as the attitude stream, so its age
            # is the age of the last sample and staleness is a real limit.
            if age > self.max_attitude_age_us:
                reasons.append(STALE_ATTITUDE)
            return reasons, age

        # GYRO_PROPAGATED: carry the attitude forward to this sample time.
        if self._q_t_us > t_us:
            # The attitude sample is stamped later than this inertial sample.
            # Propagating backwards would apply the gyroscope with a negative
            # interval, so the attitude is used as it stands.
            reasons.append(ATTITUDE_AHEAD_OF_IMU)
            return reasons, age
        if self._q_t_us == t_us:
            return reasons, age

        gap_us = t_us - self._q_t_us
        if gap_us > self.max_interval_us:
            # Propagating a gyroscope across a long gap accumulates heading
            # error quietly, so this is treated as staleness rather than
            # bridged.
            reasons.append(STALE_ATTITUDE)
            return reasons, age

        rate = self._propagation_rate(angular_rate)
        if rate is None:
            return reasons, age
        propagated = quat_integrate(self._q, rate, gap_us / MICROSECONDS)
        # The exponential map keeps the quaternion on the unit sphere to
        # machine precision. Recording the departure anyway makes any future
        # change to the integrator visible instead of hidden by the
        # normalisation that follows it.
        self._quat_norm_error = abs(float(np.linalg.norm(propagated)) - 1.0)
        self._q = propagated
        self._q_t_us = t_us
        return reasons, age

    def _propagation_rate(self, angular_rate):
        """Mean body angular rate across the interval ending at this sample.

        When the previous inertial sample sits exactly at the left edge of the
        interval, the mean of the two samples' rates is used, which is second
        order in the interval. Each sample contributes half of its own weight
        to the two intervals that bracket it; that is not the same as applying
        an angular increment twice, which would double the rotation.
        """
        if angular_rate is None:
            return None
        if self._prev_rate is not None and self._q_t_us == self._last_imu_us:
            return 0.5 * (self._prev_rate + angular_rate)
        return angular_rate

    def _remember(self, t_us, sample, acceleration):
        self._anchor_t_us = t_us
        self._anchor_a = np.asarray(acceleration, dtype=np.float64).copy()
        self._last_imu_us = t_us
        self._prev_rate = np.asarray(sample.angular_rate_body_radps, dtype=np.float64)

    def _state(self, t_us, valid, reasons, attitude_age=None):
        since_init = 0.0
        if self._init_t_us is not None and self._state_t_us is not None:
            since_init = max(0, self._state_t_us - self._init_t_us) / MICROSECONDS
        return InertialState(
            t_us=t_us,
            valid=valid,
            position_ned_m=self._position,
            velocity_ned_m_s=self._velocity,
            acceleration_ned_mps2=(self._anchor_a if self._anchor_a is not None
                                   else np.zeros(3)),
            q_body_to_ned_wxyz=(self._q if self._q is not None
                                else np.array([1.0, 0.0, 0.0, 0.0])),
            attitude_source=self._attitude_source,
            attitude_age_us=attitude_age,
            attitude_reset_count=self._reset_count,
            quat_norm_error=self._quat_norm_error,
            steps_since_init=self._steps,
            seconds_since_init=since_init,
            reason_codes=reasons,
        )
