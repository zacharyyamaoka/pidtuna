"""The auto-tuner's contracts: what goes in (a servo and the feed-forward it runs), what comes out (tuned PD gains, their proof and
the tuning log), and the one seam that touches an actuator (a plant).

WHY PD terms only: build the most accurate feed-forward model you can, then let feedback close the difference (two-degree-of-freedom
control - the best feed-forward is the plant's inverse whatever the gains are). The feed-forward is the model's job and an INPUT here,
held fixed for every run; the tuner owns kp and kd.

Units are the joint's OUTPUT frame in SI: rad, rad/s, N.m; kp N.m/rad, kd N.m.s/rad, ki N.m/(rad.s) - or, on a linear axis
(``Servo.axis == "linear"``), m, m/s, N; kp N/m, kd N.s/m (every "mrad" then reads "mm", every "N.m" reads "N"). Moteus stores its
gains per revolution, so ``Gains.from_moteus`` / ``to_moteus`` are the only place a 2 pi appears.

WHY a servo, not a catalog part: a part is the catalog black box ("a 60 mm servo + 10:1") and never carries instance facts
(bus id, gains). The tuner needs both, so a ``Servo`` is one installed unit: the part it is, where it is, the gains it has now
and the envelope it may move in. ``config.servo_from_component`` builds one from a deployment record's component.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from .log import TuningLog

TAU = 2.0 * math.pi


@dataclass(frozen=True)
class Gains:
    """PID terms at the output, SI. The tuner returns PD only: ki 0 - or, on a board whose ki is set, that ki with ilimit 0
    (``gains.board_spelling``: the same integrator-free controller)."""

    kp: float
    kd: float
    ki: float = 0.0
    # moteus servo.pid_position.ilimit (N.m): the integral is held to +-ilimit. None = held only by the torque cap (the
    # sim's behaviour before ilimit was modelled); on a board ilimit 0 switches the integrator off whatever ki is.
    ilimit: float | None = None

    @property
    def integrates(self) -> bool:
        """True when the integral term can act: ki set and ilimit not 0 (moteus holds the integral to +-ilimit)."""

        return bool(self.ki) and self.ilimit != 0.0

    def scaled(self, kp_scale: float = 1.0, kd_scale: float = 1.0) -> Gains:
        return replace(self, kp=self.kp * kp_scale, kd=self.kd * kd_scale)

    @classmethod
    def from_moteus(cls, kp: float, kd: float, ki: float = 0.0, ilimit: float | None = None) -> Gains:
        """Moteus ``servo.pid_position`` values (N.m/rev, N.m/(rev/s), N.m/(rev.s), ilimit N.m) at the board's output frame."""

        return cls(kp=kp / TAU, kd=kd / TAU, ki=ki / TAU, ilimit=ilimit)

    def to_moteus(self) -> dict[str, float]:
        out = {"kp": self.kp * TAU, "kd": self.kd * TAU, "ki": self.ki * TAU}
        if self.ilimit is not None:
            out["ilimit"] = self.ilimit
        return out

    def natural_frequency(self, inertia_kg_m2: float) -> float:
        return math.sqrt(max(self.kp, 0.0) / inertia_kg_m2)

    def damping_ratio(self, inertia_kg_m2: float, viscous_nm_s_rad: float = 0.0) -> float:
        wn = self.natural_frequency(inertia_kg_m2)
        return (self.kd + viscous_nm_s_rad) / (2.0 * wn * inertia_kg_m2) if wn > 0 else math.inf


def gravity_basis(q: Any, linear: bool) -> tuple[Any, Any]:
    """(sin-like, cos-like) gravity regressors. A rotary joint's gravity is g_s sin q + g_c cos q; a LINEAR axis (a gantry's Z,
    a belt on a slope) carries a constant force, so its basis is (0, 1) and ``gravity_cos_nm`` holds that force in N."""

    q = np.asarray(q, dtype=float)
    return (np.zeros_like(q), np.ones_like(q)) if linear else (np.sin(q), np.cos(q))


@dataclass(frozen=True)
class Feedforward:
    """Torque added after the PID, from the REFERENCE (q, qd, qdd), never the measurement.

    The Coulomb term is ``tau_c tanh(qd_ref / band)``, a shape a host can send with every command, so a sim pick plays on hardware.
    Gravity and link inertia of a multi-joint arm come from the robot model one level up (``extra_nm`` on a trace), not
    from here: a single box cannot know what it carries.
    """

    coulomb_nm: float = 0.0
    band_rad_s: float = 0.05
    viscous_nm_s_rad: float = 0.0
    inertia_kg_m2: float = 0.0
    gravity_sin_nm: float = 0.0
    gravity_cos_nm: float = 0.0
    linear: bool = False
    # Cogging compensation, keyed to the rotor: + cos_nm cos(k r q) + sin_nm sin(k r q), the torque the motor must add to slide past q
    # (a measured cogging map, sent as-is; r = rotor turns per output turn). ServoSim plays it as a host runner sends it - at the rotor
    # angle of the PREVIOUS reply (``servo_sim.cogging_command_nm``).
    ripple_harmonic: int = 0
    ripple_rotor_per_output: float = 10.0
    ripple_cos_nm: float = 0.0
    ripple_sin_nm: float = 0.0
    # "reply": keyed to the rotor angle of the previous reply - what a host runner can send per command. "reference": keyed to the
    # target's rotor angle (theta_reply + N (q_target - q_reply)); in the sim it held a geared joint's stops twice as close.
    # "firmware": the board's own cogging table (motor.cogging_dq_comp, applied every control tick at the filtered encoder angle - no
    # reply lag); board configuration, so a config write a person approves, never a per-command field.
    ripple_keyed_to: str = "reply"
    # Hold friction compensation. WHY: no integrator by design - steady-state error belongs in the feed-forward model - and the
    # Coulomb term above is keyed to the reference VELOCITY, so it is zero at every hold, exactly where stiction parks the joint.
    # While the reference holds still the host adds hold_coulomb_nm tanh(e / hold_band_rad), e = q_target - q of the PREVIOUS reply: a
    # sticking-band compensation (as in Panasonic MINAS A7's friction compensation) that fades inside the band.
    hold_coulomb_nm: float = 0.0
    hold_band_rad: float = 0.0005

    def __post_init__(self) -> None:
        # WHY refused here: a map with harmonic 0 is 0 N.m in the sim but a CONSTANT torque in a runner that evaluates cos(0)
        if (self.ripple_cos_nm or self.ripple_sin_nm) and (self.ripple_harmonic < 1 or float(self.ripple_harmonic) != int(self.ripple_harmonic)):
            # a whole number: a runner takes the harmonic as an integer (1.5 would play as 1 there and 1.5 here)
            raise ValueError(f"a cogging feed-forward needs a whole harmonic >= 1, got {self.ripple_harmonic}")
        if self.ripple_keyed_to not in ("reply", "reference", "firmware"):
            raise ValueError(f"ripple_keyed_to is 'reply', 'reference' or 'firmware', got {self.ripple_keyed_to!r}")
        if self.hold_coulomb_nm and not self.hold_band_rad > 0.0:
            raise ValueError(f"a hold friction feed-forward needs a band > 0, got {self.hold_band_rad}")

    def torque(self, q: Any, qd: Any, qdd: Any) -> Any:
        """The smooth terms at a reference. The cogging map is not here: it is keyed to the board's rotor READING per command
        (``servo_sim.cogging_command_nm``, the runner's rule) - WHY: a ripple term at n r q here would assume the rotor reads zero at
        q = 0, a third rule that matches neither the board nor the runner."""

        sin_q, cos_q = gravity_basis(q, self.linear)
        return (
            self.coulomb_nm * np.tanh(np.asarray(qd) / self.band_rad_s)
            + self.viscous_nm_s_rad * np.asarray(qd)
            + self.inertia_kg_m2 * np.asarray(qdd)
            + self.gravity_sin_nm * sin_q
            + self.gravity_cos_nm * cos_q
        )

    @property
    def is_zero(self) -> bool:
        return not any((self.coulomb_nm, self.viscous_nm_s_rad, self.inertia_kg_m2, self.gravity_sin_nm, self.gravity_cos_nm, self.ripple_cos_nm, self.ripple_sin_nm,
                        self.hold_coulomb_nm))


@dataclass(frozen=True)
class Controller:
    """What a plant plays: the gains under trial plus the feed-forward beside them (held fixed by the tuner, identical in every run)."""

    gains: Gains
    feedforward: Feedforward = field(default_factory=Feedforward)
    label: str = ""


@dataclass(frozen=True)
class PlantModel:
    """The joint as identified: tau = J qdd + b qd + tau_c tanh(qd / band) + g_s sin q + g_c cos q (output frame).

    ``source`` says whether it was identified from motion or fell back to priors; ``ci95`` holds per-term intervals when
    the fit could give them.
    """

    inertia_kg_m2: float
    viscous_nm_s_rad: float
    coulomb_nm: float
    gravity_sin_nm: float = 0.0
    gravity_cos_nm: float = 0.0
    band_rad_s: float = 0.01
    residual_nm: float = math.nan
    condition: float = math.nan
    rows: int = 0
    source: str = "identified"
    ci95: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    linear: bool = False
    # a spring-like term at the working point (N.m/rad; a linear axis N/m): a return spring, or a pendulum's gravity linearised there.
    # The closed form subtracts it: kp = J wn^2 - k. 0 = none (an identified model never fits one).
    stiffness_nm_rad: float = 0.0
    # the gearbox's dead band (rad; a linear axis m) as the description states it - what an error must also cross before the gears push
    backlash_rad: float = 0.0
    # the largest |gravity| the joint was MEASURED to hold over the tapes' reach (N.m; a linear axis N), from the paired passes, or None.
    # WHY (the five-bar): a closed chain's gravity is not g_s sin q + g_c cos q in its own angle, and the fit's extrapolation to the reach
    # read 5.8 N.m where the chain holds 6.7; ``analytic.gravity_over_reach`` takes the larger of the fit and this
    gravity_reach_nm: float | None = None

    def feedforward(
        self, coulomb_fraction: float = 1.0, *, band_rad_s: float = 0.05, viscous: bool = True, inertia: bool = True, gravity: bool = True
    ) -> Feedforward:
        """A nominal feed-forward from this model, for a CALLER to pass in (the tuner holds it fixed and never fits one). WHY its own
        band: the fit's tanh is near a sign (0.01 rad/s); a command's Coulomb term is gentler (0.05 rad/s by default), so a stop is not
        kicked by a reference that barely moves."""

        return Feedforward(
            coulomb_nm=coulomb_fraction * self.coulomb_nm,
            band_rad_s=band_rad_s,
            viscous_nm_s_rad=self.viscous_nm_s_rad if viscous else 0.0,
            inertia_kg_m2=self.inertia_kg_m2 if inertia else 0.0,
            gravity_sin_nm=self.gravity_sin_nm if gravity else 0.0,
            gravity_cos_nm=self.gravity_cos_nm if gravity else 0.0,
            linear=self.linear,
        )

    @property
    def gravity_nm(self) -> float:
        return math.hypot(self.gravity_sin_nm, self.gravity_cos_nm)

    def gravity_stiffness_at(self, q: float) -> float:
        """d(gravity torque)/dq at ``q``: the spring a pendulum's gravity adds to the error dynamics (0 on a linear axis)."""

        return 0.0 if self.linear else self.gravity_sin_nm * math.cos(q) - self.gravity_cos_nm * math.sin(q)


@dataclass(frozen=True, kw_only=True)
class Envelope:
    """Everything the tuner may do to the joint. Every tape it plans stays inside; a plant refuses what does not.

    ``travel_rad`` and ``max_speed_rad_s`` are stated, keyword only: no tape can be planned without them, and a bare ``Envelope()`` is
    refused rather than filled with an invented reach or speed. ``max_torque_nm`` is an optional cap below the servo's own: None (the
    default) means not stated, so every run is held to the servo's datasheet ``torque_limit_nm`` (``Servo.torque_cap_nm``).

    ``gain_scale_range``: an optional bound on every gain tried, relative to the servo's as-found gains (low, high). None (the default)
    bounds nothing relative: the gains are held by the analytic bounds (gain margin with the loop's delay, the velocity-noise budget,
    one encoder count against the torque cap, a third of the structural mode, the linear range) and the live gates (ringing, chatter,
    saturation, crossings). A range or a torque cap below the datasheet's is a cap on the joint's capability, so a caller who passes one
    names its source beside it: a datasheet value, a measured limit, or the owner's dated words.
    """

    # WHY no defaults (the owner's rule: "we want to use things to the maximum of their datasheet"): the old 0.3 rad, 1 rad/s and 1 N.m
    # cited nothing, and the 1 N.m one silently held any servo rated above it to 1 N.m in the sims' clamp, the tapes' easing, the chatter
    # gate, the encoder-count bound, the linear range and the oracle
    travel_rad: float
    max_speed_rad_s: float
    max_torque_nm: float | None = None
    origin_rad: float | None = None
    # WHY None (the owner's rule: "no artifical gaurds, we want to use things to the maximum of their datasheet"): the old default,
    # 0.25-2x the as-found gains, cited nothing - on a friction-dominated pendulum at zeta 0.24 it held kd under half of what the
    # objective's damping band needs, and the tune delivered nothing
    gain_scale_range: tuple[float, float] | None = None
    # kd's own range (relative to the as-found kd); None = ``gain_scale_range``. A range needs a source, as above. WHY separate: a board
    # flashed with a token kd (0.01 N.m.s/rev) and a working kp cannot reach a damped loop inside one shared scale without also allowing
    # a kp far above what the caller's source allows; kp's ceiling is evidence about the structure, kd's about the noise budget.
    kd_scale_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name, what in (("travel_rad", "reach"), ("max_speed_rad_s", "top speed")):
            value = getattr(self, name)
            if not (isinstance(value, (int, float, np.floating, np.integer)) and math.isfinite(value) and value > 0.0):
                raise ValueError(f"Envelope.{name} (the joint's stated {what}) must be finite and > 0, got {value!r}")
        if self.max_torque_nm is not None and not self.max_torque_nm > 0.0:  # NaN fails too
            raise ValueError(f"Envelope.max_torque_nm is None (the servo's datasheet limit) or a cap > 0, got {self.max_torque_nm!r}")

    @property
    def kd_range(self) -> tuple[float, float] | None:
        """kd's relative range, or None: no relative bound on kd."""

        return self.kd_scale_range or self.gain_scale_range


@dataclass(frozen=True)
class Servo:
    """One installed actuator: what it is (part, ratio), where it is (bus id), what it runs now (gains), how far it may go."""

    name: str
    gains: Gains
    envelope: Envelope
    torque_limit_nm: float
    command_rate_hz: float = 100.0
    can_id: int | None = None  # the board's id on its bus, if it has one
    part: str | None = None
    gear_ratio: float = 1.0
    priors: PlantModel | None = None
    feedforward: Feedforward = field(default_factory=Feedforward)
    notes: tuple[str, ...] = ()
    # "rotary" (rad, N.m) or "linear" (m, N): a gantry axis, a conveyor belt. Every "mrad" in a score is then a "mm".
    axis: str = "rotary"
    # SIGNED rotor turns per output turn (the board's rotor_rev against q): what target-keyed cogging needs; None = not measured
    rotor_per_output: float | None = None
    # the datasheet rotor + gearbox inertia reflected to the joint (J_rotor N^2; a linear axis: reflected mass, kg) - what the robot's
    # NOMINAL model carries; None = the description does not state it (the nominal model then has none)
    rotor_inertia_kg_m2: float | None = None
    # the first structural mode the description knows (Hz: a gearbox's or a belt's stiffness against the inertia split, from the
    # datasheet); None = none known. The tune measures it around this figure and caps the bandwidth at a third of what it finds
    structural_hz: float | None = None
    # the board's loop as configured (an ``analytic.LoopModel``: delay, current loop, velocity filter, control rate, one encoder count) -
    # configuration, not identification; None = not stated. WHY (the simulated hands): without it the tune held no analytic bound but the
    # linear range, and delivered fingers at 2-6x under the gain margin its own objective sets and 2-3x past one encoder count's share of the cap
    loop: Any = None

    @property
    def linear(self) -> bool:
        return self.axis == "linear"

    @property
    def torque_cap_nm(self) -> float:
        """The torque every run is held to (N.m; a linear axis N): the servo's datasheet ``torque_limit_nm``, or the envelope's own cap
        where it states a lower one. The one rule every clamp, gate and bound reads."""

        stated = self.envelope.max_torque_nm
        return self.torque_limit_nm if stated is None else min(stated, self.torque_limit_nm)

    @property
    def as_found(self) -> Controller:
        return Controller(self.gains, self.feedforward, label="as found")

    def with_gains(self, gains: Gains) -> Servo:
        """A new Servo running ``gains`` (the caller applies a tune's result; this one is left as it was)."""

        return replace(self, gains=gains)

    def gain_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """((kp low, kp high), (kd low, kd high)) any gain tried must sit inside: the envelope's relative range times the as-found gains,
        or (0, inf) where it sets none."""

        def bounds(value: float, scale: tuple[float, float] | None) -> tuple[float, float]:
            return (0.0, math.inf) if scale is None else (value * scale[0], value * scale[1])

        return bounds(self.gains.kp, self.envelope.gain_scale_range), bounds(self.gains.kd, self.envelope.kd_range)


@dataclass(frozen=True)
class Tape:
    """One reference motion in a hardware runner's vocabulary (held waypoints, chirps), so the same tape plays in sim and on hardware.

    ``waypoints``: minimum-jerk moves between held targets, ``legs`` = (target rad from the start, move s, dwell s); the tape
    returns to its start. ``chirp``: constant speed amplitude ``speed_rad_s`` while the frequency ramps ``f0_hz`` -> ``f1_hz``
    over ``duration_s``, then a 1 s hold. ``motion_class`` groups tapes when scoring (pickplace, cycle, jog, sweep, step, ...).
    """

    name: str
    kind: str
    legs: tuple[tuple[float, float, float], ...] = ()
    speed_rad_s: float = 0.0
    f0_hz: float = 0.0
    f1_hz: float = 0.0
    duration_s: float = 0.0
    motion_class: str = ""


@dataclass(frozen=True)
class Trace:
    """What came back from playing a tape: per row t, measured q/qd/torque and the reference that was commanded.

    ``tau_nm`` is the torque the controller asked for (moteus reports this, not a dynamometer reading). ``tau_ff_nm`` is
    the feed-forward part of it. Rows before ``prelude_s`` (a move to the tape's origin) are not part of the tape.
    """

    tape: Tape
    controller: Controller
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    tau_nm: np.ndarray
    q_target: np.ndarray
    qd_target: np.ndarray
    tau_ff_nm: np.ndarray
    torque_cap_nm: float
    prelude_s: float = 0.0
    reason: str = "complete"
    source: str = ""

    @property
    def complete(self) -> bool:
        return self.reason.startswith("complete")

    def window(self) -> Trace:
        """The tape's own rows (prelude dropped)."""

        if not len(self.t):
            return self
        keep = self.t - self.t[0] >= self.prelude_s
        arrays = {name: getattr(self, name)[keep] for name in ("t", "q", "qd", "tau_nm", "q_target", "qd_target", "tau_ff_nm")}
        return replace(self, prelude_s=0.0, **arrays)


@dataclass(frozen=True)
class Score:
    """One controller on one or more tapes, in the acceptance gates' own terms.

    A stop is a hold of >= 0.25 s after a move; its error is the mean of the hold's last 50 ms.
    ``ringing_mrad`` is the worst hold's detrended oscillation (Ziegler-Nichols' instability, seen early); ``crossings`` the most
    times the error crossed the target in one hold (a count a person can tune by, live). ``chatter_nm``
    is the torque's high-frequency RMS (the kd buzz). ``saturation`` is the fraction of rows at the torque cap.
    """

    stop_p50_mrad: float
    stop_p90_mrad: float
    stop_max_mrad: float
    stops: int
    tracking_rms_mrad: float
    max_error_mrad: float
    ringing_mrad: float
    chatter_nm: float
    saturation: float
    overshoot: float
    complete: bool
    by_class: Mapping[str, float] = field(default_factory=dict)
    crossings: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Objective:
    """What 'great' means for one joint, set before tuning - above all the damping ratio: there is no "ideal" motion, so the caller states one.

    ``stop_allocation_mrad``: the joint's stop-accuracy budget (stop p90), or None to only beat the as-found gains. ``gain_margin``:
    deploy kp at most 1/margin of the kp where ringing started (2 = Ziegler-Nichols' half, a 6 dB gain margin). ``tracking_slack``: a
    pick may track at most this much worse than the as-found gains (10 %). ``ringing_mrad``: None = 3x the joint's own hold noise, so
    the threshold travels between a 0.04 mrad quasi-direct drive and a 30 mrad geared servo.

    No feed-forward and no integrator field: the feed-forward is an input to ``tune`` held fixed, and ki is never tuned.
    """

    stop_allocation_mrad: float | None = None
    damping_ratio: float = 0.8
    gain_margin: float = 2.0
    tracking_slack: float = 1.10
    ringing_mrad: float | None = None
    max_saturation: float = 0.02
    max_chatter_fraction: float = 0.02
    repeats: int = 2
    stop_weight: float = 1.0
    tracking_weight: float = 1.0
    min_improvement: float = 0.10
    # WHY 2 mrad: an absolute ringing ceiling - however noisy the joint, a computed threshold never exceeds it
    ringing_cap_mrad: float = 2.0

    @property
    def damping_band(self) -> tuple[float, float]:
        """The damping ratios this objective admits: ``damping_ratio`` - DAMPING_BAND_BELOW to + DAMPING_BAND_ABOVE. The tuner's refine
        tries the two ends and the ratio itself; the oracle admits nothing outside it (contract amendment 1); a kd held to the noise
        budget may lower damping only to the band's floor."""

        return round(self.damping_ratio - DAMPING_BAND_BELOW, 6), round(self.damping_ratio + DAMPING_BAND_ABOVE, 6)


# WHY asymmetric: under-damping rings and overshoots past a stop; a little over-damping only slows the approach
DAMPING_BAND_BELOW, DAMPING_BAND_ABOVE = 0.15, 0.2


class _AsDescribed:
    """The default feed-forward: what the description says the robot runs now (``Servo.feedforward``, zero unless stated)."""

    def __repr__(self) -> str:
        return "AS_DESCRIBED"


AS_DESCRIBED: Any = _AsDescribed()


def held_feedforward(choice: Feedforward | None | Any, servo: Servo) -> Feedforward:
    """The feed-forward a tune holds fixed: ``AS_DESCRIBED`` -> ``servo.feedforward``; None -> none; a ``Feedforward`` -> itself."""

    if choice is AS_DESCRIBED:
        return servo.feedforward
    if choice is None:
        return Feedforward(linear=servo.linear)
    if not isinstance(choice, Feedforward):
        raise TypeError(f"a joint's feed-forward is a Feedforward or None, got {type(choice).__name__}")
    return choice


@runtime_checkable
class Plant(Protocol):
    """The only seam that moves anything: play tapes under controllers, hand back traces.

    A sim plant integrates a hidden truth; a hardware plant sends tapes to a runner and reads back its logs; a log plant only
    replays. ``run_many`` lets a plant batch (one hardware session, a process pool) - callers use ``pidtuna.plant.run_many``.
    """

    servo: Servo

    def run(self, tape: Tape, controller: Controller) -> Trace: ...


@dataclass(frozen=True)
class IdealResult:
    """The oracle for one joint of a plant whose truth is known (a sim): the ceiling a tune is measured against (``oracle.py``).

    ``closed_form``: ``analytic_controller`` on the TRUE model and loop under the same objective - the gains a perfect description
    would give (None when the truth has no closed form); ``closed_form_cost`` its cost where the guard lets it play. ``search``: the best
    admissible PD a brute-force search found on the true plant under the same feed-forward, gates and tapes. Costs are against the
    as-found gains on those tapes; ``regret`` = tuned_cost / search_cost - 1.

    ``ungraded``: why there is no regret, in words (None when there is one). WHY: a search with no admissible candidate (a guard whose kd
    cannot reach the damping band) has no ideal to grade against; ``regret`` and ``search_cost`` are then NaN, and every report prints
    this reason instead of "nan".
    """

    closed_form: Gains | None
    search: Gains
    search_cost: float
    tuned_cost: float
    regret: float
    closed_form_cost: float | None = None
    search_score: Score | None = None
    candidates: int = 0
    info: Mapping[str, Any] = field(default_factory=dict)
    ungraded: str | None = None


@dataclass
class Tuning:
    """Everything a tune returns, keyed by joint name (one joint for ``tune``, every joint for ``tune_arm``).

    ``gains``: the PD terms - the ONLY thing tuned (``Servo.with_gains`` / ``Arm.with_gains`` apply them); ``before`` / ``after``: the
    as-found and the tuned gains on held-out tapes under the same feed-forward; ``ideal``: the oracle where the plant knows its truth,
    else None; ``log``: every event and trace. ``models`` (the identified joint: J and b map (wn, zeta) to (kp, kd)), ``verdicts`` (the
    sweep's limits and thresholds) and ``notes`` explain the result; none of them carries a feed-forward.
    """

    gains: dict[str, Gains]
    before: dict[str, Score]
    after: dict[str, Score]
    ideal: dict[str, IdealResult] | None
    log: TuningLog
    models: dict[str, PlantModel] = field(default_factory=dict)
    verdicts: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Arm:
    """A robot arm: its joints as servos, base to tip, and the nominal model the robot's own feed-forward comes from.

    Each joint's ``envelope.origin_rad`` is its pose at ``home``: a joint tunes while the others hold there. The nominal
    model knows the links (gravity, link inertia, coupling) but not the payload or the friction - those are what the boxes
    and the deployment loop learn.
    """

    name: str
    joints: tuple[Servo, ...]
    model_path: str | None = None

    def joint(self, name: str) -> Servo:
        return next(servo for servo in self.joints if servo.name == name)

    def with_gains(self, gains: Mapping[str, Gains]) -> Arm:
        """A new Arm whose named joints run ``gains`` (the rest keep theirs); this one is left as it was."""

        unknown = set(gains) - {servo.name for servo in self.joints}
        if unknown:
            raise KeyError(f"no joint {sorted(unknown)} in {self.name}")
        return replace(self, joints=tuple(servo.with_gains(gains[servo.name]) if servo.name in gains else servo for servo in self.joints))

    @property
    def home(self) -> dict[str, float]:
        return {servo.name: servo.envelope.origin_rad or 0.0 for servo in self.joints}


@runtime_checkable
class ArmPlant(Protocol):
    """An arm the tuner can drive one joint at a time, or all together.

    ``joint(name, holds)`` is a ``Plant`` for one joint: its tapes play while every other joint holds home under ``holds``,
    and the nominal model's torque for the reference (gravity, link inertia, coupling) rides along as feed-forward - the
    level above the box. Its traces carry the TOTAL requested torque (so identification sees the whole inertia, which the
    feedback must handle), and its ``feedforward_terms`` are only what a box may add on top: {"coulomb", "viscous"} (a joint's own
    gravity or inertia term there would be fed twice, so ``tune`` refuses one).
    """

    arm: Arm

    def joint(self, name: str, *, holds: Mapping[str, Controller]) -> Plant: ...

    def run_arm(self, tapes_by_joint: Mapping[str, Tape], controllers: Mapping[str, Controller]) -> dict[str, Trace]: ...
