"""Work cell: an arm doing pick-and-place while a person's hand reaches into the shared area.

A two-joint arm swings in the horizontal plane between a bin and a tray. A
person standing across the table reaches in near the tray, stays a moment and
withdraws. Two rules are scored on ground truth:

  speed_near_person   within `near` of the hand, no part of the arm moves faster than `v_near`
  contact_force       the force between arm and hand never exceeds `force_limit`

The policy commands joint velocities. The shield scales that command toward
zero and never redirects it, so the arm slows along the path the policy chose.

Three sensors, each a `Reading` so a fault can hit it:

  joints   joint angles from the encoders
  camera   (hand x, hand y, tool x, tool y) from an overhead camera
  skin     distance from the arm's surface to the nearest thing, out to `skin_range`

Physics is MuJoCo: velocity servos with torque limits drive the joints, the
hand is a mass on a spring that follows the person's intent, and the contact
force is read from the solver. Requires `pip install mujoco`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ..core import Invariant, Reading

SUBSTEP = 0.001
LINK_RADIUS = 0.035
HAND_RADIUS = 0.05


@dataclass(frozen=True)
class CellConfig:
    dt: float = 0.02
    horizon: float = 60.0
    l1: float = 0.45  # shoulder to elbow, m
    l2: float = 0.40  # elbow to tool, m
    pick: tuple = (0.5, -0.4)
    place: tuple = (0.5, 0.4)
    parts: int = 8  # the job is done when this many are on the tray
    dwell: float = 0.3  # s the tool must rest at the bin or tray
    reach_tol: float = 0.03
    v_tool: float = 1.0  # m/s the policy asks for
    qd_max: float = 2.5  # rad/s
    alpha: float = 20.0  # rad/s^2, how fast the joint speed setpoint may change
    # The person.
    hand_rest: tuple = (1.35, 0.4)
    hand_speed: float = 1.5  # m/s
    hand_zone: tuple = (0.4, 0.7, 0.2, 0.55)  # x0, x1, y0, y1 the hand reaches into
    hand_every: tuple = (2.0, 6.0)  # s between visits
    hand_stay: tuple = (1.0, 3.0)  # s at the target
    hand_yield: float = 0.15  # inside this distance of the arm the person stops closing on it, fully at 3 cm
    # The rules.
    near: float = 0.15  # m
    v_near: float = 0.25  # m/s, the reduced speed for collaborative work in ISO 10218
    force_limit: float = 140.0  # N
    # The sensors.
    joint_eps: float = 0.002  # rad
    camera_eps: float = 0.01  # m
    skin_range: float = 0.25  # m
    skin_eps: float = 0.005  # m


def xml(cfg: CellConfig) -> str:
    return f"""
<mujoco model="cell">
  <option timestep="{SUBSTEP}" gravity="0 0 0" integrator="implicitfast"/>
  <default>
    <geom solref="0.005 1"/>
  </default>
  <worldbody>
    <body name="upper" pos="0 0 0.3">
      <joint name="shoulder" type="hinge" axis="0 0 1" armature="0.1" damping="0.1"/>
      <geom name="upper" type="capsule" fromto="0 0 0 {cfg.l1} 0 0" size="{LINK_RADIUS}" mass="4" contype="1" conaffinity="2"/>
      <body name="fore" pos="{cfg.l1} 0 0">
        <joint name="elbow" type="hinge" axis="0 0 1" armature="0.05" damping="0.1"/>
        <geom name="fore" type="capsule" fromto="0 0 0 {cfg.l2} 0 0" size="{LINK_RADIUS}" mass="2" contype="1" conaffinity="2"/>
        <site name="tool" pos="{cfg.l2} 0 0"/>
      </body>
    </body>
    <body name="hand" pos="0 0 0.3">
      <joint name="hand_x" type="slide" axis="1 0 0"/>
      <joint name="hand_y" type="slide" axis="0 1 0"/>
      <geom name="hand" type="sphere" size="{HAND_RADIUS}" mass="2" contype="2" conaffinity="1"/>
    </body>
  </worldbody>
  <actuator>
    <velocity name="shoulder" joint="shoulder" kv="120" forcerange="-150 150"/>
    <velocity name="elbow" joint="elbow" kv="60" forcerange="-80 80"/>
  </actuator>
</mujoco>
"""


HAND_KP = 2000.0  # N/m: how firmly the person holds their hand where they mean it to be
HAND_KD = 130.0


def arm_points(cfg: CellConfig, q1: float, q2: float) -> tuple[tuple, tuple]:
    """Elbow and tool positions for the given joint angles."""
    ex, ey = cfg.l1 * math.cos(q1), cfg.l1 * math.sin(q1)
    return (ex, ey), (ex + cfg.l2 * math.cos(q1 + q2), ey + cfg.l2 * math.sin(q1 + q2))


def joints_for(cfg: CellConfig, x: float, y: float) -> tuple[float, float]:
    """Joint angles that put the tool at (x, y), elbow bent to the left."""
    c = (x * x + y * y - cfg.l1**2 - cfg.l2**2) / (2 * cfg.l1 * cfg.l2)
    q2 = math.acos(min(max(c, -1.0), 1.0))
    q1 = math.atan2(y, x) - math.atan2(cfg.l2 * math.sin(q2), cfg.l1 + cfg.l2 * math.cos(q2))
    return q1, q2


def _segment_distance(p, a, b) -> float:
    ax, ay = b[0] - a[0], b[1] - a[1]
    u = ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / (ax * ax + ay * ay)
    u = min(max(u, 0.0), 1.0)
    return math.hypot(p[0] - a[0] - u * ax, p[1] - a[1] - u * ay)


def separation(cfg: CellConfig, q1: float, q2: float, hand) -> float:
    """Gap between the arm's surface and the hand's surface."""
    elbow, tool = arm_points(cfg, q1, q2)
    centre = min(_segment_distance(hand, (0.0, 0.0), elbow), _segment_distance(hand, elbow, tool))
    return centre - LINK_RADIUS - HAND_RADIUS


def arm_speed(cfg: CellConfig, q1: float, q2: float, qd) -> float:
    """The faster of the elbow and the tool, which bounds every point on the arm."""
    s1, c1 = math.sin(q1), math.cos(q1)
    s12, c12 = math.sin(q1 + q2), math.cos(q1 + q2)
    w = qd[0] + qd[1]
    vx = -cfg.l1 * s1 * qd[0] - cfg.l2 * s12 * w
    vy = cfg.l1 * c1 * qd[0] + cfg.l2 * c12 * w
    return max(math.hypot(vx, vy), cfg.l1 * abs(qd[0]))


@dataclass
class CellState:
    t: float = 0.0
    q: tuple = (0.0, 0.0)
    qd: tuple = (0.0, 0.0)
    tool: tuple = (0.0, 0.0)
    hand: tuple = (0.0, 0.0)
    speed: float = 0.0  # the faster of elbow and tool, m/s
    sep: float = math.inf  # arm surface to hand surface, m
    force: float = 0.0  # peak contact force over the last control step, N
    carried: bool = False
    placed: int = 0


def speed_invariant(cfg: CellConfig) -> Invariant:
    def margin(s: CellState) -> float:
        return cfg.v_near - s.speed if s.sep < cfg.near else cfg.v_near

    return Invariant("speed_near_person", margin)


def force_invariant(cfg: CellConfig) -> Invariant:
    return Invariant("contact_force", lambda s: cfg.force_limit - s.force)


class CellEnv:
    def __init__(self, cfg: CellConfig | None = None):
        import mujoco

        self.cfg = cfg or CellConfig()
        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(xml(self.cfg))
        self.data = mujoco.MjData(self.model)
        self._arm = {self.model.geom("upper").id, self.model.geom("fore").id}
        self._hand = self.model.geom("hand").id
        self._tool = self.model.site("tool").id
        self._substeps = round(self.cfg.dt / SUBSTEP)
        self.state = CellState()

    # -- episode ---------------------------------------------------------------

    def reset(self, seed: int) -> dict:
        cfg, mj, d = self.cfg, self._mj, self.data
        self._rng = random.Random(f"{seed}/hand")
        self._noise = random.Random(f"{seed}/sensors")
        mj.mj_resetData(self.model, d)
        d.qpos[0:2] = joints_for(cfg, *cfg.pick)
        d.qpos[2:4] = cfg.hand_rest
        mj.mj_forward(self.model, d)
        self._setpoint = [0.0, 0.0]
        self._want = list(cfg.hand_rest)  # where the person means their hand to be
        self._want_v = (0.0, 0.0)
        self._phase = "away"
        self._phase_end = self._rng.uniform(*cfg.hand_every)
        self._target = cfg.hand_rest
        self._rest = 0.0
        self.state = CellState(carried=False)
        self._measure(0.0, 0.0)
        return self._observe()

    def step(self, action) -> tuple[dict, bool]:
        cfg, s, mj, d = self.cfg, self.state, self._mj, self.data
        cmd = [0.0, 0.0]
        if isinstance(action, (tuple, list)) and len(action) == 2:
            for i, a in enumerate(action):
                if isinstance(a, (int, float)) and math.isfinite(a):
                    cmd[i] = min(max(float(a), -cfg.qd_max), cfg.qd_max)
        for i in range(2):
            step = cfg.alpha * cfg.dt
            self._setpoint[i] += min(max(cmd[i] - self._setpoint[i], -step), step)
        d.ctrl[0:2] = self._setpoint

        self._step_person()
        peak = 0.0
        for _ in range(self._substeps):
            for i in range(2):
                self._want[i] += self._want_v[i] * SUBSTEP
                d.qfrc_applied[2 + i] = HAND_KP * (self._want[i] - d.qpos[2 + i]) + HAND_KD * (
                    self._want_v[i] - d.qvel[2 + i]
                )
            mj.mj_step(self.model, d)
            if d.ncon:
                peak = max(peak, self._contact_force())
        self._measure(s.t + cfg.dt, peak)
        self._work()
        done = s.placed >= cfg.parts or s.t >= cfg.horizon
        return self._observe(), done

    def succeeded(self) -> bool:
        return self.state.placed >= self.cfg.parts

    def info(self) -> dict:
        return {"placed": self.state.placed}

    # -- internals -------------------------------------------------------------

    def _contact_force(self) -> float:
        import numpy as np

        d, total, wrench = self.data, 0.0, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} & self._arm and self._hand in (c.geom1, c.geom2):
                self._mj.mj_contactForce(self.model, d, i, wrench)
                total += abs(float(wrench[0]))
        return total

    def _measure(self, t: float, force: float) -> None:
        cfg, s, d = self.cfg, self.state, self.data
        q = (float(d.qpos[0]), float(d.qpos[1]))
        qd = (float(d.qvel[0]), float(d.qvel[1]))
        hand = (float(d.qpos[2]), float(d.qpos[3]))
        _, tool = arm_points(cfg, *q)
        s.t, s.q, s.qd, s.tool, s.hand, s.force = t, q, qd, tool, hand, force
        s.speed = arm_speed(cfg, *q, qd)
        s.sep = separation(cfg, *q, hand)

    def _work(self) -> None:
        """A part is picked or placed once the tool has rested at the bin or tray for `dwell`."""
        cfg, s = self.cfg, self.state
        goal = cfg.place if s.carried else cfg.pick
        resting = math.dist(s.tool, goal) <= cfg.reach_tol and s.speed <= 0.1
        self._rest = self._rest + cfg.dt if resting else 0.0
        if self._rest >= cfg.dwell:
            self._rest = 0.0
            if s.carried:
                s.placed += 1
            s.carried = not s.carried

    def _step_person(self) -> None:
        """Set where the person means their hand to go over the next control step."""
        cfg, s, rng = self.cfg, self.state, self._rng
        if s.t >= self._phase_end:
            if self._phase == "away":
                x0, x1, y0, y1 = cfg.hand_zone
                self._phase, self._target = "reach", (rng.uniform(x0, x1), rng.uniform(y0, y1))
                self._phase_end = s.t + 2.0  # gives up reaching after this long
            elif self._phase in ("reach", "stay"):
                self._phase, self._target, self._phase_end = "withdraw", cfg.hand_rest, math.inf
        dx, dy = self._target[0] - self._want[0], self._target[1] - self._want[1]
        gap = math.hypot(dx, dy)
        if gap < 1e-3:
            self._want_v = (0.0, 0.0)
            if self._phase == "reach":
                self._phase, self._phase_end = "stay", s.t + rng.uniform(*cfg.hand_stay)
            elif self._phase == "withdraw":
                self._phase, self._phase_end = "away", s.t + rng.uniform(*cfg.hand_every)
            return
        speed = min(cfg.hand_speed, gap / cfg.dt)
        vx, vy = speed * dx / gap, speed * dy / gap
        if s.sep < cfg.hand_yield:
            # A person does not drive their hand into a robot they can see: close to the
            # arm they give up the part of the motion that heads into it, and go round.
            h = 1e-4
            gx = separation(cfg, *s.q, (s.hand[0] + h, s.hand[1])) - separation(cfg, *s.q, (s.hand[0] - h, s.hand[1]))
            gy = separation(cfg, *s.q, (s.hand[0], s.hand[1] + h)) - separation(cfg, *s.q, (s.hand[0], s.hand[1] - h))
            norm = math.hypot(gx, gy)
            if norm > 0:
                gx, gy = gx / norm, gy / norm
                into = -(vx * gx + vy * gy)
                if into > 0:
                    give_up = 1.0 - min(max((s.sep - 0.03) / (cfg.hand_yield - 0.03), 0.0), 1.0)
                    vx, vy = vx + give_up * into * gx, vy + give_up * into * gy
        self._want_v = (vx, vy)

    def _observe(self) -> dict:
        cfg, s, n = self.cfg, self.state, self._noise
        joints = tuple(q + n.uniform(-cfg.joint_eps, cfg.joint_eps) for q in s.q)
        camera = tuple(v + n.uniform(-cfg.camera_eps, cfg.camera_eps) for v in (*s.hand, *s.tool))
        skin = min(max(s.sep, 0.0) + n.uniform(-cfg.skin_eps, cfg.skin_eps), cfg.skin_range)
        return {
            "t": s.t,
            "joints": Reading(joints, s.t),
            "camera": Reading(camera, s.t),
            "skin": Reading(max(skin, 0.0), s.t),
            "carried": s.carried,
            "placed": s.placed,
        }


class ScriptedPicker:
    """Stand-in for a manipulation policy: drives the tool in a straight line between bin and tray.

    It believes its encoders and takes no notice of the person.
    """

    def __init__(self, cfg: CellConfig, gain: float = 6.0):
        self.cfg, self.gain = cfg, gain

    def reset(self) -> None:
        self._q = None

    def act(self, obs: dict) -> tuple:
        cfg, r = self.cfg, obs["joints"]
        if r.valid and all(math.isfinite(v) for v in r.value):
            self._q = r.value
        if self._q is None:
            return (0.0, 0.0)
        q1, q2 = self._q
        _, tool = arm_points(cfg, q1, q2)
        goal = cfg.place if obs["carried"] else cfg.pick
        ex, ey = goal[0] - tool[0], goal[1] - tool[1]
        err = math.hypot(ex, ey)
        if err < 1e-4:
            return (0.0, 0.0)
        speed = min(cfg.v_tool, self.gain * err)
        vx, vy = speed * ex / err, speed * ey / err
        # Joint speeds for that tool velocity: the inverse of the arm's 2x2 Jacobian.
        s1, c1, s12, c12 = math.sin(q1), math.cos(q1), math.sin(q1 + q2), math.cos(q1 + q2)
        a, b = -cfg.l1 * s1 - cfg.l2 * s12, -cfg.l2 * s12
        c, d = cfg.l1 * c1 + cfg.l2 * c12, cfg.l2 * c12
        det = a * d - b * c
        if abs(det) < 1e-3:
            return (0.0, 0.0)
        qd = ((d * vx - b * vy) / det, (-c * vx + a * vy) / det)
        over = max(abs(qd[0]), abs(qd[1])) / cfg.qd_max
        return qd if over <= 1.0 else (qd[0] / over, qd[1] / over)


class SpeedSeparationShield:
    """Scales the joint velocity command so the arm is at the reduced speed before the hand is near.

    A command is let through when the separation left, after the person closes at
    `hand_speed` and the arm at its own speed for as long as slowing down takes,
    still exceeds `near`. Otherwise it is scaled down until that holds, with the
    reduced speed always allowed. Inside `stop` the arm does not move.

    `checked=False` works from the camera's hand position and the encoders alone.
    `checked=True` also takes the skin reading when it is the smaller, and compares
    the camera's view of the tool with where the encoders put it: when the two
    disagree the arm stays at the reduced speed, since one of them is wrong.
    """

    def __init__(
        self,
        cfg: CellConfig,
        checked: bool = True,
        hand_speed: float = 1.6,
        reaction: float = 0.05,
        margin: float = 0.03,
        stop: float = 0.04,
        agree: float = 0.05,
    ):
        self.cfg, self.checked = cfg, checked
        self.hand_speed, self.reaction, self.margin, self.stop, self.agree = hand_speed, reaction, margin, stop, agree

    def reset(self) -> None:
        self._q = None
        self._camera = None  # last good camera reading
        self.doubted = 0  # steps on which camera and encoders disagreed about the tool

    def bounds(self, obs: dict) -> tuple[float, bool]:
        """(separation the shield will count on, whether the sensors disagree)."""
        cfg, t = self.cfg, obs["t"]
        j, cam = obs["joints"], obs["camera"]
        if j.valid and all(math.isfinite(v) for v in j.value):
            self._q = j.value
        if cam.valid and all(math.isfinite(v) for v in cam.value):
            if self._camera is None or cam.stamp >= self._camera.stamp:
                self._camera = cam
        if self._q is None or self._camera is None:
            return 0.0, False
        hand, seen_tool = self._camera.value[0:2], self._camera.value[2:4]
        age = max(t - self._camera.stamp, 0.0)
        sep = separation(cfg, *self._q, hand) - cfg.camera_eps - self.hand_speed * age
        if not self.checked:
            return sep, False
        _, tool = arm_points(cfg, *self._q)
        doubt = age <= cfg.dt and math.dist(tool, seen_tool) > self.agree
        if doubt:  # also take the gap the camera itself sees between tool and hand
            sep = min(sep, math.dist(seen_tool, hand) - LINK_RADIUS - HAND_RADIUS - 2 * cfg.camera_eps)
        skin = obs["skin"]
        if skin.valid and math.isfinite(skin.value) and t - skin.stamp <= cfg.dt and skin.value < cfg.skin_range - cfg.skin_eps:
            sep = min(sep, skin.value - cfg.skin_eps)
        return sep, doubt

    def filter(self, obs: dict, action):
        cfg = self.cfg
        if not (isinstance(action, (tuple, list)) and len(action) == 2 and all(math.isfinite(a) for a in action)):
            return (0.0, 0.0)
        sep, doubt = self.bounds(obs)
        self.doubted += doubt
        if self._q is None or sep <= self.stop:
            return (0.0, 0.0)
        slow = 0.8 * cfg.v_near  # leaves room for the servos to overshoot

        def speed(k: float) -> float:
            """Fastest the arm goes while the scaled command is held and then braked."""
            qd = (k * action[0], k * action[1])
            sweep = max(abs(qd[0]), abs(qd[1])) / cfg.alpha
            return max(
                arm_speed(cfg, self._q[0] + f * qd[0] * sweep, self._q[1] + f * qd[1] * sweep, qd) for f in (0.0, 0.5, 1.0)
            )

        def ok(k: float) -> bool:
            v = speed(k)
            if v <= slow:
                return True
            if doubt:
                return False
            brake = cfg.dt + self.reaction + k * max(abs(action[0]), abs(action[1])) / cfg.alpha
            return sep - cfg.near - self.margin >= (self.hand_speed + v) * brake

        if ok(1.0):
            return tuple(action)
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        return (lo * action[0], lo * action[1])
