# Models

`ur5e_bare.xml` - the UR5e kinematic tree and body inertials (pos, mass, diaginertia, quat copied exactly) and the six hinge
joints (axes, ranges) from MuJoCo Menagerie's `universal_robots_ur5e/ur5e.xml` (BSD-3-Clause, Copyright 2018 ROS Industrial
Consortium; see `THIRD_PARTY_NOTICES.md`). Dropped: meshes, materials, actuators, keyframes and default classes. Each body has
one contact-free capsule (`contype=0 conaffinity=0`) so it can be drawn. Joint armature, damping and frictionloss are 0:
`plants/mujoco_arm.py` sets them per joint from its truths. Site `tool` is the flange (Menagerie's `attachment_site`). It loads
standalone, no assets.

`gantry_xyz.xml` - a hand-written 3-axis cartesian gantry: slide joints `axis_x` (6 kg carriage, moves everything) > `axis_y`
(3 kg) > `axis_z` (1.2 kg, vertical, gravity along it) > a 1.5 kg `tool_body` with site `tool`. qpos 0 is mid-travel, contacts
are off, the slides have no range (the travel guard is the stop). Truths in `plants/gantry_truths.py`.

`five_bar.xml` - generated once from a five-bar test scene; its provenance comment says what changed: the
`<actuator>` motors removed (ArmSim applies `joint_j2` / `joint_c1` torques) and a `home` keyframe added, assembled (the
`connect` closure is kept as built; ArmSim stiffens it). Truths in `plants/five_bar_truths.py`.

`hand_2.xml` ... `hand_9.xml` - written by `plants/hand_truths.hand_xml`: a palm fixed to the world, fingers as open hinge chains.

`rr_arm.xml` - a hand-written 2-DOF planar arm: hinges `shoulder` > `elbow` about y, swinging in the vertical x-z plane (gravity loads
both), a 0.30 m / 1.5 kg upper arm, a 0.25 m / 0.8 kg forearm and a 0.2 kg flange with site `tool`. Contacts off, no joint ranges.
Truths in `plants/rr_arm_truths.py`.

`xy_cartesian.xml` - a hand-written 2-axis Cartesian table: horizontal slides `axis_x` (4 kg carriage, moves everything) > `axis_y`
(1.5 kg) > a 0.5 kg tool plate with site `tool`. Gravity is perpendicular to both axes. Truths in `plants/xy_truths.py`.
