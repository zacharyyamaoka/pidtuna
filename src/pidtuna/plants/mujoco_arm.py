"""ArmSim: a simulated robot (an ``ArmPlant``) the tuner can drive one joint at a time, or all together.

Any MJCF whose actuated joints are hinges (rad, N.m) or slides (m, N; ``Servo.axis == "linear"``): a 6-DoF arm, a cartesian
gantry, a closed-chain five-bar. Joints of the fixture that are not in ``arm.joints`` are PASSIVE: no controller, no torque,
not logged; they start from the fixture's keyframe ``home`` (else qpos0), re-solved so every loop closure (``<equality>``,
kept as written) is assembled at the arm's home.

Two MuJoCo models of the same robot share one fixture:
- the TRUE robot: each joint's rotor armature, Coulomb friction (``frictionloss``, it sticks) and viscous damping from its
  ``JointTruth``, plus a point payload at the payload site (``tool``) that the robot does not know about;
- the NOMINAL robot: the same links and the datasheet rotor armature (``Servo.rotor_inertia_kg_m2``, the description's number,
  never the truth's), but no payload, no friction, no damping. This is what
  the robot's own feed-forward knows: ``mj_inverse`` on it turns a reference (q, qd, qdd) of every joint into the torque
  each joint needs (gravity, link inertia, coupling) and that rides along as feed-forward, one level above the per-joint box.

WHY the model feed-forward switches off on a closed chain or with passive joints: ``mj_inverse`` on the actuated
joints alone assumes the passive ones do not accelerate, which a loop closure or a free-swinging joint contradicts; with it off
each box owns all four terms (gravity and inertia too) and learns its own load. ``model_inertia`` / ``model_gravity`` stay
right on any topology: they project onto the motion the constraints allow.

Every joint runs the moteus position loop (``servo_sim.controller_tick``) at ``loop_hz`` behind a first-order torque lag, a
delayed and quantized encoder and a filtered, noisy velocity; the host commands at the servo's ``command_rate_hz``.

WHY the payload edits the compiled-from-spec wrist_3 inertial: a point mass at the tool site moves the body's
centre of mass and inertia; MjSpec lets the compiler re-derive every constant (subtree mass, inverse weights) from the new
inertial instead of patching a compiled model. The combined tensor is the parallel-axis sum, diagonalised to MuJoCo's
(principal inertia, orientation) form.

WHY scalar Python ticks around ``mj_step``: 40k ticks per 10 s tape and a tune plays hundreds of tapes. Six joints of scalar
locals and one ``controller_tick`` call each cost less than a numpy call per quantity per tick.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Mapping
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from .. import tapes as tape_math
from ..types import TAU, Arm, Controller, Gains, PlantModel, Servo, Tape, Trace
from .servo_sim import GAIN_SLACK, OVERSPEED_FACTOR, OVERSPEED_MARGIN_RAD_S, TRAVEL_MARGIN_RAD, _POOLS, _pool, controller_tick, pool_workers

PREROLL_S = 0.5  # holding home under the controllers before t = 0 (gravity, friction and the payload reach equilibrium)
PAYLOAD_SITE = "tool"
HOME_KEY = "home"  # the fixture keyframe passive joints start from (and the loop-closure solve starts at)
CLOSURE_TOLERANCE = 1e-10  # m: the passive-joint solve's residual at home
# WHY a stiff friction constraint: MuJoCo's default solref (0.02 s) lets a joint creep through its dry-friction band;
# real geared joints stick, so the sim's must too. 2 ms is eight timesteps at 4 kHz, soft enough to stay stable.
FRICTION_SOLREF = (0.002, 1.0)
# WHY noslip: even a stiff soft constraint creeps (1-2 mrad per 0.5 s measured on a wrist hold); the noslip pass makes a
# stuck joint stay stuck, which is what the stop-error gates and the Coulomb identification assume.
NOSLIP_ITERATIONS = 5
# WHY stiff loop closures (measured on the five-bar): at the source scene's own solimp (0.99, 0.999) the constraint's
# regularisation made the crank's initial response to a torque read 18 % lighter than the rigid linkage's (j2 2.6 %); at
# (0.9999, 0.99999) both are within 0.3 % and the loop stays closed to ~10 um through a 0.25 rad move.
CLOSURE_SOLREF = (0.002, 1.0)
CLOSURE_SOLIMP = (0.9999, 0.99999, 0.001, 0.5, 2.0)


@dataclass(frozen=True)
class JointTruth:
    """The hidden per-joint actuator + friction (output frame, SI). The tuner never sees it; tests compare against it."""

    armature_kg_m2: float  # rotor inertia reflected to the joint (J_rotor N^2); a slide: reflected mass, kg
    coulomb_nm: float  # MuJoCo frictionloss (dry friction, it sticks); a slide: N
    viscous_nm_s_rad: float  # MuJoCo damping; a slide: N.s/m
    torque_bandwidth_hz: float = 300.0
    velocity_filter_hz: float = 200.0
    encoder_counts_per_rev: float = 2**17  # a slide: counts per metre
    measurement_delay_s: float = 0.0005
    velocity_noise_rad_s: float = 0.0


def _spec(path: Path, loop_hz: float) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(path))
    spec.option.timestep = 1.0 / loop_hz
    return spec


def _add_point_payload(spec: mujoco.MjSpec, payload_kg: float, site_name: str = PAYLOAD_SITE) -> None:
    """Fold a point mass at the payload site into its body's inertial (mass, centre of mass, principal inertia)."""

    site = spec.site(site_name)
    if site is None:
        raise ValueError(f"no site {site_name!r} for the payload")
    body = site.parent
    if not body.explicitinertial:
        raise ValueError(f"body {body.name!r} (parent of site {site_name!r}) has no explicit inertial to fold a payload into")
    mass_body, com_body = float(body.mass), np.array(body.ipos, float)
    rotation = np.empty(9)
    quat_body = np.array(body.iquat, float)
    mujoco.mju_quat2Mat(rotation, quat_body / np.linalg.norm(quat_body))  # WHY normalise: the fixture writes quat="1 0 0 1"
    rotation = rotation.reshape(3, 3)
    inertia_body = rotation @ np.diag(np.array(body.inertia, float)) @ rotation.T
    point = np.array(site.pos, float)
    mass = mass_body + payload_kg
    com = (mass_body * com_body + payload_kg * point) / mass
    inertia = inertia_body.copy()
    for part_mass, part_com in ((mass_body, com_body), (payload_kg, point)):
        offset = part_com - com
        inertia += part_mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))
    values, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1.0
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, axes.flatten())
    body.mass, body.ipos, body.inertia, body.iquat = mass, com, values, quat


def _equality_rows(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """The loop-closure residual and its Jacobian (dense, nv columns) after ``mj_forward``: MuJoCo puts equality rows first."""

    rows = int(data.ne)
    if not rows:
        return np.zeros(0), np.zeros((0, model.nv))
    if mujoco.mj_isSparse(model):
        jacobian = np.zeros((data.nefc, model.nv))
        mujoco.mju_sparse2dense(jacobian, data.efc_J, data.efc_J_rownnz, data.efc_J_rowadr, data.efc_J_colind)
    else:
        jacobian = data.efc_J[: data.nefc * model.nv].reshape(data.nefc, model.nv)
    return data.efc_pos[:rows].copy(), jacobian[:rows].copy()


def _null_space(matrix: np.ndarray, columns: int) -> np.ndarray:
    if not matrix.size:
        return np.eye(columns)
    _, singular, vt = np.linalg.svd(matrix)
    rank = int(np.sum(singular > 1e-9 * max(float(singular.max(initial=0.0)), 1e-300)))
    return vt[rank:].T


class _Rig:
    """The compiled true + nominal models, their joint indices and the assembled home (rebuilt per process, never pickled)."""

    def __init__(self, sim: ArmSim):
        joints = sim.arm.joints
        path = sim.mjcf_path
        true_spec = _spec(path, sim.loop_hz)
        true_spec.option.noslip_iterations = NOSLIP_ITERATIONS
        if sim.payload_kg:
            _add_point_payload(true_spec, sim.payload_kg, sim.payload_site)
        self.true = true_spec.compile()
        self.nominal = _spec(path, sim.loop_hz).compile()
        for model in (self.true, self.nominal):
            model.eq_solref[:] = CLOSURE_SOLREF
            model.eq_solimp[:] = CLOSURE_SOLIMP
        self.true_data = mujoco.MjData(self.true)
        self.nominal_data = mujoco.MjData(self.nominal)
        qpos, dof = [], []
        for servo in joints:
            joint_id = mujoco.mj_name2id(self.true, mujoco.mjtObj.mjOBJ_JOINT, servo.name)
            if joint_id < 0:
                raise ValueError(f"joint {servo.name!r} is not in {path}")
            qpos.append(int(self.true.jnt_qposadr[joint_id]))
            dof.append(int(self.true.jnt_dofadr[joint_id]))
            truth = sim.truths[servo.name]
            # WHY the nominal armature from the Servo: copied from the hidden truth, doubling a hand's true rotor inertia would move
            # its analytic start (kp 23.8 -> 39.1) with the description unchanged
            self.true.dof_armature[dof[-1]] = truth.armature_kg_m2
            self.nominal.dof_armature[dof[-1]] = servo.rotor_inertia_kg_m2 or 0.0
            for model, friction in ((self.true, True), (self.nominal, False)):
                model.dof_frictionloss[dof[-1]] = truth.coulomb_nm if friction else 0.0
                model.dof_damping[dof[-1]] = truth.viscous_nm_s_rad if friction else 0.0
            self.true.dof_solref[dof[-1]] = FRICTION_SOLREF
        self.qpos_index = np.array(qpos)
        self.dof_index = np.array(dof)
        actuated = set(dof)
        self.passive_dofs = np.array([index for index in range(self.true.nv) if index not in actuated], int)
        self.nominal.dof_frictionloss[self.passive_dofs] = 0.0
        self.nominal.dof_damping[self.passive_dofs] = 0.0
        passive = [joint_id for joint_id in range(self.true.njnt) if int(self.true.jnt_dofadr[joint_id]) not in actuated]
        self.passive_joints = tuple(mujoco.mj_id2name(self.true, mujoco.mjtObj.mjOBJ_JOINT, joint_id) for joint_id in passive)
        self.passive_qpos_index = np.array([int(self.true.jnt_qposadr[joint_id]) for joint_id in passive], int)
        self.closed = bool(self.true.neq)
        self.home_qpos = self._assembled_home(np.array([servo.envelope.origin_rad or 0.0 for servo in joints]))

    def assembled(self, actuated: np.ndarray) -> np.ndarray:
        """Full qpos with the actuated joints at ``actuated`` and the passive ones re-solved into the loop closures."""

        return self._assembled_home(np.asarray(actuated, float))

    def _assembled_home(self, home: np.ndarray) -> np.ndarray:
        """Full qpos at the arm's home: actuated joints at home, passive ones from the keyframe (else qpos0), then moved
        (Gauss-Newton on the closure residual, passive dofs only) until every loop closes."""

        model = self.nominal
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, HOME_KEY)
        qpos = np.array(model.key_qpos[key] if key >= 0 else model.qpos0, float)
        qpos[self.qpos_index] = home
        if not self.closed or not len(self.passive_dofs):
            return qpos
        data = mujoco.MjData(model)
        for _ in range(50):
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            residual, jacobian = _equality_rows(model, data)
            if np.linalg.norm(residual) < CLOSURE_TOLERANCE:
                return qpos
            velocity = np.zeros(model.nv)
            velocity[self.passive_dofs] = -np.linalg.lstsq(jacobian[:, self.passive_dofs], residual, rcond=None)[0]
            mujoco.mj_integratePos(model, qpos, velocity, 1.0)
        raise ValueError(f"the loop closures do not assemble at home (residual {np.linalg.norm(residual):.3g})")

    def projection(self, dof: int, *, true: bool = False, qpos: np.ndarray | None = None) -> tuple[float, np.ndarray]:
        """(effective inertia, motion direction v with v[dof] = 1) of actuated ``dof`` at home on the NOMINAL model (``true``: the
        TRUE one - payload in, the truth's armature; oracles and tests only), every other actuated dof locked, passive dofs free
        within the loop closures: a unit torque at ``dof`` accelerates it 1 / J_eff."""

        model = self.true if true else self.nominal
        data = mujoco.MjData(model)
        data.qpos[:] = self.home_qpos if qpos is None else qpos
        mujoco.mj_forward(model, data)
        mass = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, mass)
        free = np.concatenate(([dof], self.passive_dofs)).astype(int)
        _, jacobian = _equality_rows(model, data)
        basis = _null_space(jacobian[:, free], len(free))  # motions of (dof, passive) the closures allow
        reduced = basis.T @ mass[np.ix_(free, free)] @ basis
        drive = basis[0]  # a torque at dof in the reduced coordinates
        response = basis @ np.linalg.solve(reduced, drive)  # the acceleration a unit torque at dof produces
        direction = np.zeros(model.nv)
        direction[free] = response / response[0]
        return float(1.0 / response[0]), direction

    def static_gravity(self, actuated: np.ndarray) -> np.ndarray:
        """The actuated torques that hold the NOMINAL arm still at ``actuated`` (passives re-closed): S^T tau + Jc^T lambda = g(q), least
        squares over (tau, lambda). On an open chain it is the gravity torque itself; on a closed one the loop carries its share."""

        model = self.nominal
        data = self._static_data if getattr(self, "_static_data", None) is not None else mujoco.MjData(model)
        self._static_data = data
        data.qpos[:] = self.assembled(actuated)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        columns = [np.eye(model.nv)[:, self.dof_index]]
        if self.closed:
            columns.append(_equality_rows(model, data)[1].T)
        solution = np.linalg.lstsq(np.hstack(columns), data.qfrc_bias, rcond=None)[0]
        return solution[: len(self.dof_index)]

    def gravity(self, direction: np.ndarray, *, true: bool = False, qpos: np.ndarray | None = None) -> float:
        model = self.true if true else self.nominal
        data = mujoco.MjData(model)
        data.qpos[:] = self.home_qpos if qpos is None else qpos
        mujoco.mj_forward(model, data)
        return float(direction @ data.qfrc_bias)


def _gain_refusal(servo: Servo, controller: Controller) -> str | None:
    (kp_low, kp_high), (kd_low, kd_high) = servo.gain_bounds()
    gains = controller.gains
    for name, value, low, high in (("kp", gains.kp, kp_low, kp_high), ("kd", gains.kd, kd_low, kd_high)):
        slack = GAIN_SLACK * max(abs(low), abs(high))
        if not (low - slack <= value <= high + slack):
            return f"{servo.name}: {name} {value:.6g} outside [{low:.6g}, {high:.6g}] (the servo's gain bounds)"
    return None


class ArmSim:
    """A simulated arm (an ``ArmPlant``): tapes play under controllers against the hidden true arm.

    ``model_feedforward=False`` drops the nominal model's torque (a debug switch: it shows what the links alone do to a
    hold - the feed-forward is what makes the arm hold at all). A closed chain or passive joints drop it too
    (``model_feedforward_active``); each joint's box then owns gravity and inertia as well.
    ``payload_site``: the site whose body carries the hidden point payload.
    """

    def __init__(
        self,
        arm: Arm,
        truths: Mapping[str, JointTruth],
        *,
        mjcf_path: str | Path,
        payload_kg: float = 0.0,
        seed: int = 0,
        workers: int | None = None,
        loop_hz: float = 4000.0,
        model_feedforward: bool = True,
        payload_site: str = PAYLOAD_SITE,
        static_model_feedforward: bool = False,
    ):
        missing = [servo.name for servo in arm.joints if servo.name not in truths]
        if missing:
            raise ValueError(f"no JointTruth for {missing}")
        rates = {servo.command_rate_hz for servo in arm.joints}
        if len(rates) != 1:
            raise ValueError(f"every joint of an arm commands at one rate, got {sorted(rates)}")
        self.arm = arm
        self.truths = dict(truths)
        self.mjcf_path = Path(mjcf_path)
        self.payload_kg = payload_kg
        self.seed = seed
        self.workers = workers
        self.loop_hz = loop_hz
        self.model_feedforward = model_feedforward
        self.payload_site = payload_site
        # WHY: with the model feed-forward off (a closed chain), each box's gravity is a sin/cos of its own angle fitted at home - mm off
        # at stops far from home, where a real runner feeds the model's gravity at every pose. This adds the nominal model's STATIC
        # gravity (``_Rig.static_gravity``: loop-consistent, no inertia) on any topology; off by default so tuning keeps each box owning
        # its load. Strip the boxes' own gravity terms when it is on, or gravity is fed twice.
        self.static_model_feedforward = static_model_feedforward
        self._rig: _Rig | None = None
        self.last_run: dict = {}  # diagnostics of the last in-process run: loop-closure error, passive joint paths

    def __getstate__(self) -> dict:
        # WHY: an MjModel does not pickle; a worker process rebuilds its own lazily
        state = dict(self.__dict__)
        state["_rig"] = None
        return state

    def _built(self) -> _Rig:
        if self._rig is None:
            self._rig = _Rig(self)
        return self._rig

    def with_seed(self, seed: int) -> ArmSim:
        return ArmSim(
            self.arm,
            self.truths,
            mjcf_path=self.mjcf_path,
            payload_kg=self.payload_kg,
            seed=seed,
            workers=self.workers,
            loop_hz=self.loop_hz,
            model_feedforward=self.model_feedforward,
            payload_site=self.payload_site,
            static_model_feedforward=self.static_model_feedforward,
        )

    @property
    def model_feedforward_active(self) -> bool:
        """Whether the nominal model's ``mj_inverse`` torque rides along: asked for, and the actuated joints are all there is."""

        rig = self._built()
        return self.model_feedforward and not rig.closed and not len(rig.passive_dofs)

    @property
    def passive_joints(self) -> tuple[str, ...]:
        return self._built().passive_joints

    def _dof(self, name: str) -> int:
        return int(self._built().dof_index[[servo.name for servo in self.arm.joints].index(name)])

    def model_inertia(self, name: str) -> float:
        """The NOMINAL model's effective inertia (kg.m2; a slide: kg) of actuated joint ``name`` at home, every other actuated
        joint locked, passive joints free and loop closures respected; rotor armature included. Open chain: ``M[dof, dof]``."""

        return self._built().projection(self._dof(name))[0]

    def model_gravity(self, name: str) -> float:
        """The nominal gravity torque (N.m; a slide: N) actuated joint ``name`` holds at home, the other actuated joints locked."""

        rig = self._built()
        return rig.gravity(rig.projection(self._dof(name))[1])

    def true_joint_model(self, name: str) -> PlantModel:
        """The joint as the hidden TRUE robot has it: effective inertia (payload in, the truth's armature; the same constrained
        projection as ``model_inertia``), the truth's Coulomb and viscous friction, the true gravity at home as a pendulum through
        home (a slide: a constant force).

        For ORACLES AND TESTS ONLY (docs/oracle_study.py's "analytic on a perfect model" and "oracle-tuned" rungs): the tuner never
        calls it - it reads the description and measures the rest. The passive joints' own friction is not in it.
        """

        rig, truth, servo = self._built(), self.truths[name], self.arm.joint(name)
        inertia, direction = rig.projection(self._dof(name), true=True)
        gravity = rig.gravity(direction, true=True)
        home = servo.envelope.origin_rad or 0.0
        gravity_sin, gravity_cos = (0.0, gravity) if servo.linear else (gravity * math.sin(home), gravity * math.cos(home))
        return PlantModel(inertia_kg_m2=inertia, viscous_nm_s_rad=truth.viscous_nm_s_rad, coulomb_nm=truth.coulomb_nm, gravity_sin_nm=gravity_sin,
                          gravity_cos_nm=gravity_cos, source="TRUE model (oracle)", linear=servo.linear)

    def true_gravity_over(self, name: str, reach: float, points: int = 9) -> float:
        """The largest |gravity torque| the TRUE robot puts on joint ``name`` over home +- ``reach`` (every other actuated joint at home,
        passive joints re-assembled into the loop closures at each pose). Oracles and tests only.

        WHY (round 3, the five-bar): ``true_joint_model`` is a pendulum through home - 3.86 N.m at most over J2's reach - where the closed
        chain's real torque climbs to 6.69 N.m at one end."""

        rig = self._built()
        index = [servo.name for servo in self.arm.joints].index(name)
        home = np.array([servo.envelope.origin_rad or 0.0 for servo in self.arm.joints])
        dof, worst = self._dof(name), 0.0
        for offset in np.linspace(-reach, reach, points):
            actuated = home.copy()
            actuated[index] += offset
            qpos = rig.assembled(actuated)
            _, direction = rig.projection(dof, true=True, qpos=qpos)
            worst = max(worst, abs(rig.gravity(direction, true=True, qpos=qpos)))
        return worst

    def true_held_gravity(self, name: str, reach: float, points: int = 5) -> float:
        """The largest |gravity| joint ``name`` is MEASURED to hold on the true robot over home +- ``reach``: at each of ``points`` positions
        it is brought in from below and from above under its as-found gains, and the mean of the two steady torques (friction cancels) is
        the load there. Oracles and tests only; cached per joint and reach.

        WHY measured (the five-bar, closed chain): the constrained projection of the bias force read 3.86 N.m at home and 6.69 N.m at the
        reach, but the true robot's J2 holds 2.77 N.m coming down and 3.56 N.m coming up at home - 3.16 N.m - under soft loop closures
        and passive-joint friction the projection does not carry. The rules are graded on what the joint really holds."""

        cache = self.__dict__.setdefault("_held_gravity", {})
        key = (name, round(reach, 9), points)
        if key not in cache:
            from ..types import Tape

            from ..types import Controller, Gains

            servo = self.arm.joint(name)
            plant = self.joint(name, holds={})
            controller = Controller(self.held_gravity_gains(name), servo.feedforward, label="held gravity")
            edge, worst = 0.99 * servo.envelope.travel_rad, 0.0
            for offset in np.linspace(-reach, reach, points):
                held = []
                for via in (max(offset - 0.05 * reach - 0.005, -edge), min(offset + 0.05 * reach + 0.005, edge)):
                    tape = Tape("held gravity", "waypoints", legs=((round(via, 6), 0.6, 0.2), (round(float(offset), 6), 0.6, 1.2)), motion_class="ident")
                    trace = plant.run(tape, controller)
                    t = trace.t
                    settled = (t > 1.6) & (t < 2.3)  # the second hold's last 0.7 s, before the tape returns to the origin
                    if trace.reason != "complete" or not settled.any():
                        raise ValueError(f"{name}: the held-gravity hold at {offset:+.3g} rad did not finish ({trace.reason})")
                    held.append(float(np.mean(trace.tau_nm[settled])))
                worst = max(worst, abs(0.5 * (held[0] + held[1])))
            cache[key] = worst
        return cache[key]

    def held_gravity_gains(self, name: str) -> Gains:
        """The gains ``true_held_gravity`` holds joint ``name`` with: the closed form at the highest bandwidth the TRUE loop allows (gain
        margin 2 with its delay, current loop and filter; the velocity-noise budget; one encoder count against the cap), inside a gain
        range the servo sets. Oracles and tests only.

        WHY stiff: factory gains sag a closed chain's joint past its travel under its own weight. WHY from the true loop and not a gain
        range (the owner's rule: no capability cap without a source): the hold once took 0.99x the top of a range the cases carried, and a
        servo now carries none. The linear range is left out: its budget needs the very gravity this hold measures."""

        from ..analytic import LoopModel, analytic_controller

        servo, truth, configured = self.arm.joint(name), self.truths[name], self.loop(name)
        quantum = ((1.0 if servo.linear else TAU) / truth.encoder_counts_per_rev) if truth.encoder_counts_per_rev > 0 else 0.0
        loop = LoopModel(delay_s=configured["delay_s"], torque_bandwidth_hz=configured["torque_bandwidth_hz"], velocity_filter_hz=configured["velocity_filter_hz"],
                         loop_hz=configured["loop_hz"], velocity_noise_rad_s=truth.velocity_noise_rad_s, position_quantum_rad=quantum,
                         torque_cap_nm=min(servo.envelope.max_torque_nm, servo.torque_limit_nm))  # fmt: skip
        gains, _ = analytic_controller(self.true_joint_model(name), loop)
        (_, kp_high), (_, kd_high) = servo.gain_bounds()
        return Gains(min(gains.kp, kp_high), min(gains.kd, kd_high))

    def loop(self, name: str) -> dict[str, float]:
        """The joint's configured loop (what an analytic stability margin needs), from its hidden truth."""

        truth = self.truths[name]
        return {
            "delay_s": truth.measurement_delay_s,
            "torque_bandwidth_hz": truth.torque_bandwidth_hz,
            "velocity_filter_hz": truth.velocity_filter_hz,
            "loop_hz": self.loop_hz,
        }

    def joint(self, name: str, *, holds: Mapping[str, Controller] | None = None) -> ArmJointPlant:
        return ArmJointPlant(self, name, dict(holds or {}))

    def _controllers(self, controllers: Mapping[str, Controller]) -> list[Controller]:
        return [controllers.get(servo.name) or servo.as_found for servo in self.arm.joints]

    def refusal(self, tapes_by_joint: Mapping[str, Tape], controllers: Mapping[str, Controller]) -> str | None:
        for name in tapes_by_joint:
            if name not in self.truths:
                return f"unknown joint {name!r}"
        for servo, controller in zip(self.arm.joints, self._controllers(controllers)):
            if controller.feedforward.hold_coulomb_nm:
                return f"{servo.name}: ArmSim plays no hold friction feed-forward yet (ServoSim does); refused rather than dropped"
            if controller.feedforward.ripple_cos_nm or controller.feedforward.ripple_sin_nm:
                # WHY: a cogging map is keyed to the board's rotor reading (ServoSim / hardware); played here it would be keyed to the
                # reference with no rotor offset - a third rule that matches neither
                return f"{servo.name}: ArmSim models no rotor cogging; a cogging feed-forward plays on ServoSim or hardware"
            tape = tapes_by_joint.get(servo.name)
            why = (tape_math.fits(tape, servo) if tape is not None else None) or _gain_refusal(servo, controller)
            if why:
                return why
        return None

    def run_arm(self, tapes_by_joint: Mapping[str, Tape], controllers: Mapping[str, Controller]) -> dict[str, Trace]:
        """Every joint with a tape plays it at once (a joint whose tape ended holds its last target); the rest hold home."""

        if not tapes_by_joint:
            raise ValueError("refused: no tape to play")
        why = self.refusal(tapes_by_joint, controllers)
        if why:
            raise ValueError(f"refused: {why}")
        return self._simulate(dict(tapes_by_joint), self._controllers(controllers))

    def _simulate(self, tapes_by_joint: dict[str, Tape], controllers: list[Controller]) -> dict[str, Trace]:
        rig = self._built()
        model, data = rig.true, rig.true_data
        joints = self.arm.joints
        count = len(joints)
        order = range(count)
        loop_hz, command_hz = self.loop_hz, joints[0].command_rate_hz
        dt = 1.0 / loop_hz
        ticks_per_command = loop_hz / command_hz
        preroll_commands = int(round(PREROLL_S * command_hz))
        duration = max(tape_math.duration_s(tape) for tape in tapes_by_joint.values())
        rows = int(duration * command_hz + 1e-9) + 1
        total_ticks = int(math.ceil((preroll_commands + rows) * ticks_per_command)) + 2

        home = np.array([servo.envelope.origin_rad or 0.0 for servo in joints])
        caps = [min(servo.envelope.max_torque_nm, servo.torque_limit_nm) for servo in joints]
        truths = [self.truths[servo.name] for servo in joints]

        # the reference of every joint at every command: absolute position, velocity, acceleration
        t_command = np.arange(rows) / command_hz
        q_ref, qd_ref, qdd_ref = (np.zeros((rows, count)) for _ in range(3))
        for index, servo in enumerate(joints):
            q_ref[:, index] = home[index]
            tape = tapes_by_joint.get(servo.name)
            if tape is not None:
                q_rel, qd_ref[:, index], qdd_ref[:, index] = tape_math.render(tape, t_command)
                q_ref[:, index] += q_rel

        # feed-forward per command: each joint's box (from its own reference) + the nominal model's inverse dynamics
        nominal, nominal_data = rig.nominal, rig.nominal_data
        dofs, qadr = rig.dof_index, rig.qpos_index

        def inverse(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
            nominal_data.qpos[qadr], nominal_data.qvel[dofs], nominal_data.qacc[dofs] = q, qd, qdd
            mujoco.mj_inverse(nominal, nominal_data)
            return nominal_data.qfrc_inverse[dofs].copy()

        ff = np.zeros((rows, count))
        for index, controller in enumerate(controllers):
            ff[:, index] = controller.feedforward.torque(q_ref[:, index], qd_ref[:, index], qdd_ref[:, index])
        zeros = np.zeros(count)
        ff_hold = np.array([controller.feedforward.torque(home[index], 0.0, 0.0) for index, controller in enumerate(controllers)], float)
        if self.model_feedforward_active:
            for row in range(rows):
                ff[row] += inverse(q_ref[row], qd_ref[row], qdd_ref[row])
            ff_hold += inverse(home, zeros, zeros)
        elif self.static_model_feedforward:
            for row in range(rows):
                ff[row] += rig.static_gravity(q_ref[row])
            ff_hold += rig.static_gravity(home)
        ff_rows, q_rows, qd_rows = ff.tolist(), q_ref.tolist(), qd_ref.tolist()
        ff_hold_list, home_list, zero_list = ff_hold.tolist(), home.tolist(), zeros.tolist()

        kp = [controller.gains.kp for controller in controllers]
        kd = [controller.gains.kd for controller in controllers]
        ki = [controller.gains.ki for controller in controllers]
        ilimits = [controller.gains.ilimit for controller in controllers]  # WHY carried: ignored, any ilimit would play alike
        lag_alpha = [1.0 - math.exp(-TAU * truth.torque_bandwidth_hz * dt) for truth in truths]
        filter_alpha = [1.0 - math.exp(-TAU * truth.velocity_filter_hz * dt) for truth in truths]
        delay_ticks = [int(round(truth.measurement_delay_s * loop_hz)) for truth in truths]
        quantum = [
            ((1.0 if servo.linear else TAU) / truth.encoder_counts_per_rev) if truth.encoder_counts_per_rev > 0 else 0.0
            for servo, truth in zip(joints, truths)
        ]
        noise_scale = [truth.velocity_noise_rad_s for truth in truths]
        noise = None
        if any(noise_scale):
            key = zlib.crc32(("|".join(f"{name}:{tape.name}" for name, tape in sorted(tapes_by_joint.items()))).encode())
            noise = (np.random.default_rng([self.seed & 0xFFFFFFFF, key]).standard_normal((total_ticks, count)) * np.array(noise_scale)).tolist()
        travel_limit = [servo.envelope.travel_rad + TRAVEL_MARGIN_RAD for servo in joints]
        speed_limit = [OVERSPEED_FACTOR * servo.envelope.max_speed_rad_s + OVERSPEED_MARGIN_RAD_S for servo in joints]

        # start at home, at rest (passive joints assembled): holds begin at equilibrium of the nominal links
        mujoco.mj_resetData(model, data)
        data.qpos[:] = rig.home_qpos
        mujoco.mj_forward(model, data)
        closed, passive_qpos = rig.closed, rig.passive_qpos_index
        loop_error, passive_rows = 0.0, []
        efc_pos = data.efc_pos
        q_true, qd_true = list(home_list), list(zero_list)
        history = [list(home_list)]  # true positions at the start of each tick, for the encoder delay
        qd_filtered = list(zero_list)
        tau_applied = [max(-caps[index], min(caps[index], ff_hold_list[index])) for index in order]
        control_q, control_qd, integral = list(home_list), list(zero_list), list(zero_list)
        cmd_q, cmd_qd, cmd_ff = list(home_list), list(zero_list), list(ff_hold_list)
        logs = [([], [], [], [], [], [], []) for _ in order]  # t, q, qd, tau, q_target, qd_target, tau_ff
        reason = "complete"
        culprit = -1  # the joint whose guard stopped the run
        floor, exp = math.floor, math.exp
        command_index = -preroll_commands  # negative = pre-roll (not logged)
        next_command_tick = 0.0
        row = -1
        tau_request = [0.0] * count
        qfrc, qpos_array, qvel_array = data.qfrc_applied, data.qpos, data.qvel
        q_seen = [0.0] * count
        qd_seen = [0.0] * count

        for tick in range(total_ticks):
            logged = False
            if tick >= next_command_tick - 1e-9:
                if command_index >= rows:
                    break
                if command_index >= 0:
                    cmd_q, cmd_qd, cmd_ff = q_rows[command_index], qd_rows[command_index], ff_rows[command_index]
                else:
                    cmd_q, cmd_qd, cmd_ff = home_list, zero_list, ff_hold_list
                control_q, control_qd = list(cmd_q), list(cmd_qd)  # a new command latches the control positions
                logged = command_index >= 0
                for index in order:
                    position = q_true[index]
                    if position != position:
                        reason = "diverged"
                    elif abs(qd_true[index]) > speed_limit[index]:
                        reason = "overspeed"
                    elif logged and abs(position - home_list[index]) > travel_limit[index]:
                        reason = "travel"
                    if reason != "complete":
                        culprit = index
                        break
                if reason != "complete":
                    break
                row = command_index
                command_index += 1
                next_command_tick = (command_index + preroll_commands) * ticks_per_command
                if logged and closed:
                    loop_error = max(loop_error, float(np.linalg.norm(efc_pos[: data.ne])))
                    passive_rows.append(qpos_array[passive_qpos].tolist())

            # sensors: delayed, quantized position; filtered, noisy velocity
            for index in order:
                seen = history[tick - delay_ticks[index]][index] if tick >= delay_ticks[index] else home_list[index]
                step = quantum[index]
                q_seen[index] = floor(seen / step + 0.5) * step if step else seen
                qd_filtered[index] += filter_alpha[index] * (qd_true[index] - qd_filtered[index])
                qd_seen[index] = qd_filtered[index] + noise[tick][index] if noise is not None else qd_filtered[index]

            for index in order:
                tau_request[index], control_q[index], integral[index] = controller_tick(
                    q_seen[index], qd_seen[index], control_q[index], control_qd[index], integral[index],
                    kp[index], kd[index], ki[index], cmd_ff[index], caps[index], dt, ilimits[index],
                )  # fmt: skip
                tau_applied[index] += lag_alpha[index] * (tau_request[index] - tau_applied[index])
            if logged:
                for index in order:
                    log = logs[index]
                    log[0].append(row / command_hz)
                    log[1].append(q_seen[index])
                    log[2].append(qd_seen[index])
                    log[3].append(tau_request[index])
                    log[4].append(cmd_q[index])
                    log[5].append(cmd_qd[index])
                    log[6].append(cmd_ff[index])

            qfrc[dofs] = tau_applied
            mujoco.mj_step(model, data)
            q_true = qpos_array[qadr].tolist()
            qd_true = qvel_array[dofs].tolist()
            history.append(q_true)

        self.last_run = {
            "loop_error_m": loop_error,  # worst loop-closure residual over the logged rows (0 for an open chain)
            "passive": {name: np.asarray(column, float) for name, column in zip(rig.passive_joints, zip(*passive_rows))} if passive_rows else {},
        }
        traces = {}
        for index, servo in enumerate(joints):
            tape = tapes_by_joint.get(servo.name)
            if tape is None:
                continue
            arrays = [np.asarray(values, float) for values in logs[index]]
            traces[servo.name] = Trace(
                tape=tape,
                controller=controllers[index],
                t=arrays[0],
                q=arrays[1],
                qd=arrays[2],
                tau_nm=arrays[3],
                q_target=arrays[4],
                qd_target=arrays[5],
                tau_ff_nm=arrays[6],
                torque_cap_nm=caps[index],
                prelude_s=0.0,
                # WHY name the culprit (2026-11-13, the full arm): one joint's guard stops the whole run, and every joint's trace said
                # "travel"; the arm check then blamed all seven and backed every one off, the tuned wrist with them
                reason=reason if reason == "complete" or index == culprit else f"stopped ({joints[culprit].name} {reason})",
                source=f"sim:{self.arm.name}:{servo.name}",
            )
        return traces


def _run_job(job: tuple["ArmJointPlant", Tape, Controller]) -> Trace:
    plant, tape, controller = job
    return plant.run(tape, controller)


class ArmJointPlant:
    """One joint of an ``ArmSim`` as a ``Plant``: its tapes play while every other joint holds home under ``holds``."""

    # WHY 0: each row logs the torque requested on the tick the new command latched (see identify.interval_mean_torque)
    torque_sample_phase = 0.0

    def __init__(self, sim: ArmSim, name: str, holds: Mapping[str, Controller]):
        self.sim = sim
        self.name = name
        self.holds = dict(holds)
        self.servo = sim.arm.joint(name)

    @property
    def feedforward_terms(self) -> frozenset[str]:
        """What a caller's per-joint feed-forward may carry: Coulomb and viscous only while gravity, link inertia and coupling ride in
        as the nominal model's feed-forward; with that off (asked, or a closed chain) all four."""

        if self.sim.model_feedforward_active:
            return frozenset({"coulomb", "viscous"})
        return frozenset({"coulomb", "viscous", "inertia", "gravity"})

    def with_seed(self, seed: int) -> ArmJointPlant:
        return ArmJointPlant(self.sim.with_seed(seed), self.name, self.holds)

    def run(self, tape: Tape, controller: Controller) -> Trace:
        controllers = {**self.holds, self.name: controller}
        why = self.sim.refusal({self.name: tape}, controllers)
        if why:
            raise ValueError(f"refused: {why}")
        trace = self.sim._simulate({self.name: tape}, self.sim._controllers(controllers))[self.name]
        return replace(trace, source=f"sim:{self.sim.arm.name}:{self.name}")

    def run_many(self, jobs: list[tuple[Tape, Controller]]) -> list[Trace]:
        jobs = list(jobs)
        workers = self.sim.workers or pool_workers(len(jobs))
        if len(jobs) <= 2 or workers <= 1:
            return [self.run(tape, controller) for tape, controller in jobs]
        payload = [(self, tape, controller) for tape, controller in jobs]
        try:
            return list(_pool(workers).map(_run_job, payload))
        except BrokenProcessPool:
            _POOLS.pop(workers, None)
            return list(_pool(workers).map(_run_job, payload))
