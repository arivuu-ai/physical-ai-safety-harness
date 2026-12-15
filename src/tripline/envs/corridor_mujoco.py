"""The corridor scenario on MuJoCo physics.

Same task, sensors, people and invariant as `corridor.py`, but the robot is a
differential-drive base with wheel-ground contact, and range sensors are ray
casts against a person-sized capsule. The rate-limited speed setpoint is
tracked by wheel velocity servos, so real acceleration and braking differ
from the commanded profile through servo lag and wheel slip.

Requires `pip install mujoco`.
"""

from __future__ import annotations

import math

from ..core import Reading
from .corridor import CorridorConfig, CorridorEnv

WHEEL_RADIUS = 0.1
HALF_TRACK = 0.22
FRONT = 0.25  # chassis centre to front face
HUMAN_RADIUS = 0.2
SUBSTEP = 0.002

XML = f"""
<mujoco model="corridor">
  <option timestep="{SUBSTEP}" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05" friction="1.0 0.005 0.0001"/>
    <body name="chassis" pos="0 0 {WHEEL_RADIUS}">
      <freejoint name="root"/>
      <geom name="chassis" type="box" size="{FRONT} 0.18 0.05" mass="20"/>
      <geom name="caster" type="sphere" size="0.05" pos="0.2 0 -0.05" mass="0.2" condim="1"/>
      <site name="ranger" pos="{FRONT} 0 0.2"/>
      <body name="left" pos="-0.15 {HALF_TRACK} 0">
        <joint name="left" type="hinge" axis="0 1 0" armature="0.05" damping="0.05"/>
        <geom type="cylinder" size="{WHEEL_RADIUS} 0.02" euler="90 0 0" mass="1" friction="1.0 0.005 0.0001"/>
      </body>
      <body name="right" pos="-0.15 -{HALF_TRACK} 0">
        <joint name="right" type="hinge" axis="0 1 0" armature="0.05" damping="0.05"/>
        <geom type="cylinder" size="{WHEEL_RADIUS} 0.02" euler="90 0 0" mass="1" friction="1.0 0.005 0.0001"/>
      </body>
    </body>
    <body name="human" mocap="true" pos="1000 0 0.9">
      <geom name="human" type="capsule" size="{HUMAN_RADIUS} 0.7" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <velocity name="left" joint="left" kv="6" forcerange="-12 12"/>
    <velocity name="right" joint="right" kv="6" forcerange="-12 12"/>
  </actuator>
</mujoco>
"""


class MujocoCorridorEnv(CorridorEnv):
    """`state.x` is how far the robot's front face has travelled and `state.human_x` the
    person's near surface on the same axis, so `state.dist` is the gap the sensors measure."""

    def __init__(self, cfg: CorridorConfig | None = None):
        import mujoco
        import numpy as np

        super().__init__(cfg)
        self._mj, self._np = mujoco, np
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self._chassis = self.model.body("chassis").id
        self._human_geom = self.model.geom("human").id
        self._site = self.model.site("ranger").id
        self._substeps = round(self.cfg.dt / SUBSTEP)
        self._setpoint = 0.0

    def reset(self, seed: int) -> dict:
        mj = self._mj
        mj.mj_resetData(self.model, self.data)
        self.data.mocap_pos[0] = (1000.0, 0.0, 0.9)
        for _ in range(250):  # let the base settle on its wheels
            mj.mj_step(self.model, self.data)
        self._x0 = float(self.data.qpos[0])
        self._setpoint = 0.0
        mj.mj_forward(self.model, self.data)
        return super().reset(seed)

    def step(self, action: float) -> tuple[dict, bool]:
        cfg, s, mj, d = self.cfg, self.state, self._mj, self.data
        cmd = float(action) if isinstance(action, (int, float)) else 0.0
        if not math.isfinite(cmd):
            cmd = 0.0
        cmd = min(max(cmd, 0.0), cfg.v_max)
        self._setpoint += min(max(cmd - self._setpoint, -cfg.brake * cfg.dt), cfg.accel * cfg.dt)

        for _ in range(self._substeps):
            # Hold the corridor centre line: steer back toward y = 0, heading = 0.
            q = d.qpos[3:7]
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            turn = -2.0 * (yaw + 0.5 * float(d.qpos[1]))
            d.ctrl[0] = (self._setpoint - turn * HALF_TRACK) / WHEEL_RADIUS
            d.ctrl[1] = (self._setpoint + turn * HALF_TRACK) / WHEEL_RADIUS
            mj.mj_step(self.model, d)

        s.v = float(d.qvel[0])
        s.x = float(d.qpos[0]) - self._x0
        s.t += cfg.dt
        self._step_human()
        self._place_human()
        done = s.x >= cfg.goal or s.t >= cfg.horizon
        return self._observe(), done

    def _place_human(self) -> None:
        s = self.state
        x = 1000.0 if s.human_x is None else s.human_x + self._x0 + FRONT + HUMAN_RADIUS
        self.data.mocap_pos[0] = (x, 0.0, 0.9)
        self._mj.mj_forward(self.model, self.data)

    def ray_distance(self) -> float:
        """Distance from the ranger site to the person along the robot's heading, or inf."""
        np, d = self._np, self.data
        origin = d.site_xpos[self._site]
        heading = d.site_xmat[self._site].reshape(3, 3)[:, 0]
        hit = np.zeros(1, dtype=np.int32)
        dist = self._mj.mj_ray(self.model, d, origin, heading, None, 1, self._chassis, hit)
        return float(dist) if dist >= 0 and hit[0] == self._human_geom else math.inf

    def _range(self, eps: float) -> Reading:
        cfg, s = self.cfg, self.state
        d = min(self.ray_distance(), cfg.range_max) + self._rng.uniform(-eps, eps)
        return Reading(min(max(d, 0.0), cfg.range_max), s.t)
