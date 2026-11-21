"""The tune's damping counts gravity's spring about the operating pose: zeta = (kd + b) / (2 sqrt((kp + k_g) J)), k_g = dG/dq there.

WHY (``pidtuna sim lever`` on its stated loop, pidtuna e9ec001): the identified model carries gravity as g_s sin q + g_c cos q but no
spring, so every damping the tune held - the objective's band, the grid's zetas, the analytic bounds at each damping - read
(kd + b) / (2 sqrt(kp J)). About the lever's origin gravity adds 3.9 N.m/rad to kp in the error dynamics (the truth's own spring, which
the oracle counts), and the grid's zeta 0.68 point, admissible on the model, sat at zeta 0.61 on the truth - 6 % under the band's 0.65
floor. Only the 10 %-cheaper rule kept it from being delivered; a pick by cost alone (``min_improvement=0``) delivers it.
"""

from __future__ import annotations

import math

from pidtuna import gains as gainlib
from pidtuna import tune
from pidtuna.oracle import rules_on_truth, true_model
from pidtuna.plants.demo_joints import STOP_ALLOCATION_MRAD, demo_joint
from pidtuna.plants.servo_sim import ServoSim
from pidtuna.types import Objective
from test_admissible_on_truth import TRUTH_SLACK  # the truth test's slack, read from it so the two never drift


def test_a_gravity_loaded_joints_zeta_068_pick_is_not_under_the_floor_on_the_truth():
    servo, truth = demo_joint("lever")
    objective = Objective(stop_allocation_mrad=STOP_ALLOCATION_MRAD["lever"], min_improvement=0.0)  # the cheapest admissible: the floor's grid point
    plant = ServoSim(servo, truth)
    tuning = tune(servo, plant, objective, oracle=False)
    gains, model, verdict = tuning.gains["lever"], tuning.models["lever"], tuning.verdicts["lever"]
    origin = servo.envelope.origin_rad or 0.0
    band_low = objective.damping_band[0]
    assert verdict["zeta_tuned"] < objective.damping_ratio - 0.05, f"the pick is not the band floor's grid point: {verdict['zeta_tuned']:.3f}"

    # the damping the tune held the pick to is the one gravity's spring leaves, on what it identified (J, b and gravity)
    spring = model.gravity_stiffness_at(origin)
    assert spring > 0.5 * true_model(plant).stiffness_nm_rad  # a hanging lever: gravity restores (the truth's 3.9 N.m/rad)
    zeta_with_spring = (gains.kd + model.viscous_nm_s_rad) / (2.0 * math.sqrt((gains.kp + spring) * model.inertia_kg_m2))
    assert verdict["zeta_tuned"] == gainlib.bandwidth_of(gains, model)[1]
    assert math.isclose(verdict["zeta_tuned"], zeta_with_spring, rel_tol=1e-9), (verdict["zeta_tuned"], zeta_with_spring)
    assert verdict["zeta_tuned"] >= band_low * (1.0 - 1e-6)

    # and on the truth it lands on the floor, within the slack the truth test grants a tune for what it identified (was 6.2 % under)
    floor = rules_on_truth(plant, servo, gains, objective)["damping floor"]
    print(f"delivered kp {gains.kp:.4g} kd {gains.kd:.4g}: zeta {verdict['zeta_tuned']:.4f} on the tune's model (spring {spring:.4g} N.m/rad), "
          f"{floor['value']:.4f} on the truth against the floor {band_low}")
    assert floor["ratio"] <= 1.0 + TRUTH_SLACK, f"zeta {floor['value']:.4f} on the truth, {floor['ratio'] - 1:.1%} under the floor {band_low}"
