"""Immutable sensor events, monitor reports, and the boundary between them.

Everything the monitor is allowed to see is defined here, and so is everything
it is not. The separation is the point of the module, not a formality: a
detector that can reach the unmodified GNSS channel, the injected offset, the
scenario label or the source filename will score well for reasons that have
nothing to do with navigation, and the failure is invisible in the results.

So the records split in two.

`ImuSample`, `Attitude` and `GnssFix` are **inputs**. A monitor may read them.
`Report` is what it returns.

`Evaluation` holds the unmodified fix, the event label, the onset time and the
injected offset. It is **never** passed to a monitor. `assert_detector_safe`
enforces that, and `scrub` produces the input-only view of a stream.

Arrays are frozen on construction, so a monitor cannot mutate a sample that a
later stage will read, and timestamps are integer microseconds on one
monotonic origin -- see `navcore.frames` for why.
"""
import enum
from dataclasses import dataclass, field, fields
from typing import Optional, Tuple

import numpy as np

from navcore.frames import as_vector, quat_normalize

MICROSECONDS = 1_000_000


class Quality(enum.IntEnum):
    """How much the producer vouches for a sample. Ordered worst to best."""
    INVALID = 0
    DEGRADED = 1
    NOMINAL = 2


class FixValidity(enum.IntEnum):
    """GNSS solution class, following the usual receiver reporting."""
    NO_FIX = 0
    FIX_2D = 2
    FIX_3D = 3
    FIX_3D_AUGMENTED = 4       # DGPS, SBAS or RTK


class AttitudeSource(enum.Enum):
    """Where an attitude came from. This decides whether it is admissible.

    An attitude produced by a filter that fused GNSS is not independent of the
    GNSS being checked, so using it as a witness against that GNSS is circular.
    Recording the provenance is what lets a run refuse it.
    """
    INERTIAL_ONLY = "inertial_only"          # gyro, accelerometer, magnetometer
    GNSS_AIDED_FILTER = "gnss_aided_filter"  # e.g. EKF3 output in an ArduPilot log
    SIMULATED_TRUTH = "simulated_truth"
    UNKNOWN = "unknown"


#: Sources that may witness against a GNSS channel. See the class docstring.
INDEPENDENT_OF_GNSS = frozenset({AttitudeSource.INERTIAL_ONLY,
                                 AttitudeSource.SIMULATED_TRUTH})


class IntegrityState(enum.Enum):
    """What the monitor currently believes. Health and suspicion are separate.

    `UNAVAILABLE` means the monitor cannot judge -- stale or missing input. It
    is not a quiet `NOMINAL`, and a high score is never by itself evidence of
    an attack, only of inconsistency.
    """
    WARMING = "warming"
    NOMINAL = "nominal"
    SUSPECT = "suspect"
    ALERT = "alert"
    UNAVAILABLE = "unavailable"


def _check_time(t_us, name="t_us"):
    if isinstance(t_us, bool) or not isinstance(t_us, (int, np.integer)):
        raise TypeError(f"{name} must be integer microseconds, got {type(t_us).__name__}")
    if t_us < 0:
        raise ValueError(f"{name} must not be negative, got {t_us}")
    return int(t_us)


@dataclass(frozen=True)
class ImuSample:
    """One inertial measurement. Specific force, not acceleration."""
    t_us: int
    specific_force_body_mps2: np.ndarray
    angular_rate_body_radps: np.ndarray
    quality: Quality = Quality.NOMINAL
    arrival_us: Optional[int] = None

    def __post_init__(self):
        object.__setattr__(self, "t_us", _check_time(self.t_us))
        object.__setattr__(self, "specific_force_body_mps2",
                           as_vector(self.specific_force_body_mps2, 3, "specific_force_body_mps2"))
        object.__setattr__(self, "angular_rate_body_radps",
                           as_vector(self.angular_rate_body_radps, 3, "angular_rate_body_radps"))
        object.__setattr__(self, "quality", Quality(self.quality))
        if self.arrival_us is not None:
            object.__setattr__(self, "arrival_us", _check_time(self.arrival_us, "arrival_us"))


@dataclass(frozen=True)
class Attitude:
    """Body-to-navigation attitude, scalar-first, with its provenance.

    `reset_count` increments whenever the producing filter reinitialised. A
    change means the attitude before and after are not continuous, so any
    integration carried across the boundary is invalid.
    """
    t_us: int
    q_body_to_ned_wxyz: np.ndarray
    source: AttitudeSource = AttitudeSource.UNKNOWN
    reset_count: int = 0
    quality: Quality = Quality.NOMINAL
    arrival_us: Optional[int] = None

    def __post_init__(self):
        object.__setattr__(self, "t_us", _check_time(self.t_us))
        object.__setattr__(self, "q_body_to_ned_wxyz", quat_normalize(self.q_body_to_ned_wxyz))
        object.__setattr__(self, "source", AttitudeSource(self.source))
        object.__setattr__(self, "quality", Quality(self.quality))
        if int(self.reset_count) < 0:
            raise ValueError("reset_count must not be negative")
        object.__setattr__(self, "reset_count", int(self.reset_count))
        if self.arrival_us is not None:
            object.__setattr__(self, "arrival_us", _check_time(self.arrival_us, "arrival_us"))

    @property
    def independent_of_gnss(self):
        return self.source in INDEPENDENT_OF_GNSS


@dataclass(frozen=True)
class GnssFix:
    """A reported position in the navigation frame. Possibly a lie.

    This is the channel under test. Nothing here is assumed true, including
    the covariance, which the receiver also reports and an attacker also
    controls.
    """
    t_us: int
    position_ned_m: np.ndarray
    validity: FixValidity = FixValidity.FIX_3D
    covariance_m2: Optional[np.ndarray] = None
    satellites: Optional[int] = None
    quality: Quality = Quality.NOMINAL
    arrival_us: Optional[int] = None

    def __post_init__(self):
        object.__setattr__(self, "t_us", _check_time(self.t_us))
        object.__setattr__(self, "position_ned_m",
                           as_vector(self.position_ned_m, 3, "position_ned_m"))
        object.__setattr__(self, "validity", FixValidity(self.validity))
        object.__setattr__(self, "quality", Quality(self.quality))
        if self.covariance_m2 is not None:
            cov = np.asarray(self.covariance_m2, dtype=np.float64).reshape(3, 3).copy()
            if not np.isfinite(cov).all():
                raise ValueError("covariance_m2 must be finite")
            if not np.allclose(cov, cov.T, atol=1e-9):
                raise ValueError("covariance_m2 must be symmetric")
            if np.any(np.diag(cov) < 0):
                raise ValueError("covariance_m2 must have non-negative variances")
            cov.setflags(write=False)
            object.__setattr__(self, "covariance_m2", cov)
        if self.satellites is not None:
            object.__setattr__(self, "satellites", int(self.satellites))
        if self.arrival_us is not None:
            object.__setattr__(self, "arrival_us", _check_time(self.arrival_us, "arrival_us"))

    @property
    def usable(self):
        return self.validity >= FixValidity.FIX_3D and self.quality > Quality.INVALID


@dataclass(frozen=True)
class Report:
    """What the monitor says at one instant.

    `input_health` and `integrity_state` are deliberately separate. A stale
    input must never be presented as healthy, and a large residual is a
    statement about disagreement, not about intent.
    """
    t_us: int
    eligible: bool
    input_health: Quality
    integrity_state: IntegrityState
    latched: bool = False
    reason_codes: Tuple[str, ...] = ()
    residual_ned_m: Optional[np.ndarray] = None
    score: Optional[float] = None
    threshold: Optional[float] = None
    source_age_us: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "t_us", _check_time(self.t_us))
        object.__setattr__(self, "eligible", bool(self.eligible))
        object.__setattr__(self, "latched", bool(self.latched))
        object.__setattr__(self, "input_health", Quality(self.input_health))
        object.__setattr__(self, "integrity_state", IntegrityState(self.integrity_state))
        object.__setattr__(self, "reason_codes", tuple(str(c) for c in self.reason_codes))
        if self.residual_ned_m is not None:
            object.__setattr__(self, "residual_ned_m",
                               as_vector(self.residual_ned_m, 3, "residual_ned_m"))
        object.__setattr__(self, "source_age_us",
                           {str(k): _check_time(v, f"source_age_us[{k}]")
                            for k, v in dict(self.source_age_us).items()})


@dataclass(frozen=True)
class Evaluation:
    """Scoring-side truth. Never give this to a monitor.

    Held apart so that the thing which knows the right answer and the thing
    being graded are different objects, and passing one where the other is
    expected fails loudly rather than inflating a score.
    """
    run_id: str
    reference: Optional[GnssFix] = None       # the unmodified fix
    event_label: str = "clean"
    onset_us: Optional[int] = None
    injection_delta_ned_m: Optional[np.ndarray] = None

    def __post_init__(self):
        object.__setattr__(self, "run_id", str(self.run_id))
        object.__setattr__(self, "event_label", str(self.event_label))
        if self.onset_us is not None:
            object.__setattr__(self, "onset_us", _check_time(self.onset_us, "onset_us"))
        if self.injection_delta_ned_m is not None:
            object.__setattr__(self, "injection_delta_ned_m",
                               as_vector(self.injection_delta_ned_m, 3, "injection_delta_ned_m"))


#: The only types a monitor may be handed.
DETECTOR_INPUTS = (ImuSample, Attitude, GnssFix)


class TruthLeak(AssertionError):
    """Raised when scoring-side information reaches the monitor's input."""


def assert_detector_safe(event):
    """Return `event` if a monitor may see it, else raise `TruthLeak`.

    Call this at the monitor's own entry point. A test that merely inspects
    the runner proves nothing about what the monitor actually received.
    """
    if isinstance(event, DETECTOR_INPUTS):
        return event
    if isinstance(event, Evaluation):
        raise TruthLeak(
            f"Evaluation for run {event.run_id!r} reached the monitor. It carries "
            "the unmodified fix, the event label and the injected offset.")
    raise TruthLeak(
        f"{type(event).__name__} is not a permitted monitor input; "
        f"expected one of {', '.join(t.__name__ for t in DETECTOR_INPUTS)}")


def scrub(stream):
    """Yield only the input events of a mixed stream, checking each one."""
    for event in stream:
        if isinstance(event, Evaluation):
            continue
        yield assert_detector_safe(event)


#: Ordering for events sharing a timestamp. A fix is offered before the
#: inertial data of the same instant, so a monitor forms its residual against
#: the state it had *before* that interval's propagation, never after. This
#: matches the 2-D runner's behaviour and is pinned by test.
_ORDER = {GnssFix: 0, Attitude: 1, ImuSample: 2}


def sort_key(event):
    """Deterministic key: sample time, then the fixed type order."""
    return (event.t_us, _ORDER[type(event)])


def merge(*streams, strict=True):
    """Merge input streams into one time-ordered stream.

    Duplicates -- same type and same timestamp -- are dropped, because an event
    delivered twice would be integrated twice. A backwards step in a single
    stream is a clock reset and is raised when `strict`, since silently sorting
    it away would splice two different time origins into one trajectory.
    """
    events = []
    for stream in streams:
        previous = None
        for event in stream:
            assert_detector_safe(event)
            if strict and previous is not None and event.t_us < previous:
                raise ValueError(
                    f"{type(event).__name__} went backwards: {previous} then "
                    f"{event.t_us} us. Split the input at the clock reset.")
            previous = event.t_us
            events.append(event)
    events.sort(key=sort_key)
    merged, seen = [], set()
    for event in events:
        marker = (type(event), event.t_us)
        if marker in seen:
            continue
        seen.add(marker)
        merged.append(event)
    return tuple(merged)


def realised_rate_hz(events):
    """Measured rate of a stream, from its own timestamps.

    A requested rate is an intention. This is what the recording contains, and
    the two differ whenever a producer rounds a sample stride.
    """
    times = [e.t_us for e in events]
    if len(times) < 2 or times[-1] <= times[0]:
        return None
    return (len(times) - 1) * MICROSECONDS / (times[-1] - times[0])


def interval_s(earlier_us, later_us):
    """Integration interval in seconds. The one place microseconds become float."""
    if later_us <= earlier_us:
        raise ValueError(f"interval must advance, got {earlier_us} to {later_us} us")
    return (later_us - earlier_us) / MICROSECONDS


def describe(event):
    """Short, side-effect-free summary for logs and failure messages."""
    parts = [f"{type(event).__name__}@{event.t_us}us"]
    for item in fields(event):
        if item.name in ("t_us", "arrival_us"):
            continue
        value = getattr(event, item.name)
        if isinstance(value, np.ndarray):
            parts.append(f"{item.name}=[{', '.join(f'{v:.4g}' for v in value.reshape(-1))}]")
        elif value is not None and value != ():
            parts.append(f"{item.name}={getattr(value, 'name', value)}")
    return " ".join(parts)
