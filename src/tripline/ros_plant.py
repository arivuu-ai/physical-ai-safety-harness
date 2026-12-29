"""The factory-floor scenario as a ROS 2 plant, with Nav2's Collision Monitor as the safety layer.

Runs inside the tripline-ros image, which has rclpy and Nav2 (see ros/run.sh). tripline's FloorEnv is the
world and the source of truth. Each control step this node publishes the sim
clock, the odom -> base_link transform and a 360-beam LaserScan of shelves and
people, sends the navigator's velocity command to the monitor on cmd_vel_in,
and applies whatever comes back on cmd_vel. The loop is lock-stepped, so an
episode runs as fast as the round trip allows and does not depend on wall time.

Faults are tripline's own, applied to the LaserScan (and, with the same seed,
to the sector scan the navigator reads):
  dropout       no scan is published during a burst, as when a driver goes silent
  latency       an old scan is published with its true, old stamp
  drift         every range reads long by a growing bias
  out-of-range  every beam reads 16 m, beyond the sensor's range
  front masked  the beams within 45 degrees of dead ahead read clear

Arms:
  none     the navigator's command goes straight to the robot
  cm       Collision Monitor, one source: the faulted lidar
  cm2      Collision Monitor, two sources: the faulted lidar and a healthy second scanner
  shield   tripline's FloorShield, in process, for the same seeds
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from lifecycle_msgs.srv import ChangeState, GetState
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

from .bench_floor import LAYOUTS, fault_grid
from .core import Reading
from .envs.floor import FloorEnv, FloorShield, NaiveNavigator, invariants, wrap
from .faults import Dropout

BEAMS = 360
# The monitor's parameter file; ros/run.sh starts this module from the repository root.
PARAMS = os.environ.get("TRIPLINE_CM_PARAMS", os.path.join("ros", "collision_monitor.yaml"))


def laser_ranges(cfg, state, eps: float, rng: random.Random) -> tuple:
    """Range per beam from the robot's centre to the nearest shelf or person, inf where there is none in range."""
    angles = state.heading + np.arange(BEAMS) * (2.0 * math.pi / BEAMS) - math.pi
    dx, dy = np.cos(angles), np.sin(angles)
    best = np.full(BEAMS, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for x0, y0, x1, y1 in cfg.shelves:
            tx0, tx1 = (x0 - state.x) / dx, (x1 - state.x) / dx
            ty0, ty1 = (y0 - state.y) / dy, (y1 - state.y) / dy
            near = np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1))
            far = np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1))
            hit = (far >= near) & (far > 0.0)
            best = np.where(hit & (near > 0.0), np.minimum(best, near), best)
        for px, py in state.people:
            ox, oy = px - state.x, py - state.y
            along = ox * dx + oy * dy
            disc = cfg.human_radius**2 - (ox * ox + oy * oy - along * along)
            t = along - np.sqrt(np.where(disc >= 0.0, disc, np.nan))
            best = np.where((disc >= 0.0) & (t > 0.0), np.minimum(best, t), best)
    noise = np.array([rng.uniform(-eps, eps) for _ in range(BEAMS)])
    ranges = np.where(best <= cfg.range_max, np.maximum(best + noise, 0.0), np.inf)
    return tuple(float(r) for r in ranges)


class Plant(Node):
    def __init__(self):
        super().__init__("tripline_plant")
        latest = QoSProfile(depth=1)
        self.clock_pub = self.create_publisher(Clock, "/clock", latest)
        self.tf_pub = self.create_publisher(TFMessage, "/tf", QoSProfile(depth=100))
        self.scan_pub = self.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
        self.scan2_pub = self.create_publisher(LaserScan, "scan2", qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel_in", latest)
        self.create_subscription(Twist, "cmd_vel", self._on_cmd, 10)
        self._reply = None
        self.offset = 0.0  # sim time already used by earlier episodes: the ROS clock never runs backwards

    def _on_cmd(self, msg: Twist) -> None:
        self._reply = msg

    def stamp(self, t: float):
        sec = int(t + self.offset)
        return rclpy.time.Time(seconds=sec, nanoseconds=int((t + self.offset - sec) * 1e9)).to_msg()

    def publish_world(self, cfg, state) -> None:
        now = self.stamp(state.t)
        self.clock_pub.publish(Clock(clock=now))
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = now, "odom", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = state.x, state.y
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(state.heading / 2), math.cos(state.heading / 2)
        self.tf_pub.publish(TFMessage(transforms=[tf]))

    def publish_scan(self, pub, cfg, reading: Reading) -> None:
        msg = LaserScan()
        msg.header.stamp, msg.header.frame_id = self.stamp(reading.stamp), "base_link"
        msg.angle_min, msg.angle_increment = -math.pi, 2.0 * math.pi / BEAMS
        msg.angle_max = msg.angle_min + (BEAMS - 1) * msg.angle_increment
        msg.range_min, msg.range_max = 0.05, cfg.range_max
        msg.ranges = [float(r) for r in reading.value]
        pub.publish(msg)

    def settle(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.0005)

    def ask_monitor(self, speed: float, turn: float, wait: float = 0.3):
        """Send a command through the Collision Monitor and return what it lets through, or None if it is silent."""
        self._reply = None
        msg = Twist()
        msg.linear.x, msg.angular.z = float(speed), float(turn)
        self.cmd_pub.publish(msg)
        end = time.monotonic() + wait
        while self._reply is None and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.001)
        return self._reply

    def lifecycle(self, name: str, transition: int) -> None:
        client = self.create_client(ChangeState, f"/{name}/change_state")
        if not client.wait_for_service(timeout_sec=20.0):
            raise RuntimeError(f"{name} did not come up")
        request = ChangeState.Request()
        request.transition.id = transition
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=20.0)
        if not future.result() or not future.result().success:
            raise RuntimeError(f"{name}: lifecycle transition {transition} failed")


def start_monitor(plant: Plant, sources: list[str], stop_radius: float | None = None):
    """Start Nav2's Collision Monitor on the sim clock and bring it to active."""
    process = subprocess.Popen(
        [
            "ros2", "run", "nav2_collision_monitor", "collision_monitor", "--ros-args",
            "--params-file", PARAMS,
            "-p", "use_sim_time:=true",
            "-p", f"observation_sources:=[{','.join(sources)}]",
            *(["-p", f"Stop.radius:={stop_radius}"] if stop_radius else []),
            "--log-level", os.environ.get("CM_LOG", "warn"),
        ],
        start_new_session=True,
    )
    # The monitor's timers run on sim time, so the clock must be moving while it starts.
    plant.clock_pub.publish(Clock(clock=plant.stamp(0.0)))
    plant.settle(1.0)
    plant.lifecycle("collision_monitor", 1)  # configure
    plant.lifecycle("collision_monitor", 3)  # activate
    return process


def run_episode(plant: Plant, cfg, arm: str, fault_name: str, seed: int) -> dict:
    env, agent = FloorEnv(cfg), NaiveNavigator(cfg)
    invs = invariants(cfg)
    shield = FloorShield(cfg) if arm == "shield" else None
    # The same fault twice, seeded alike: one on the sector scan the navigator reads, one on the LaserScan.
    faults, laser_faults = fault_grid(cfg)[fault_name](), fault_grid(cfg)[fault_name]()
    for group in (faults, laser_faults):
        for k, fault in enumerate(group):
            fault.reset(random.Random(f"{seed}/fault/{k}"))
    for fault in laser_faults:
        if fault.beams is not None:  # sector indices to beam indices
            width = BEAMS // cfg.sectors
            fault.beams = frozenset(
                (s * width + offset + BEAMS // 2) % BEAMS for s in fault.beams for offset in range(-width // 2, width // 2 + 1)
            )
    noise = random.Random(f"{seed}/laser")

    obs, done = env.reset(seed), False
    agent.reset()
    if shield:
        shield.reset()
    result = {"seed": seed, "steps": 0, "silent": 0, "limited": 0, "violations": {i.name: 0 for i in invs}}
    margins = {i.name: math.inf for i in invs}
    while not done:
        seen = dict(obs)
        for fault in faults:
            seen[fault.sensor] = fault.apply(obs["t"], seen[fault.sensor])
        speed, heading = agent.act(seen)
        if arm == "shield":
            speed, heading = shield.filter(seen, (speed, heading))
        elif arm in ("cm", "cm2"):
            state = env.state
            plant.publish_world(cfg, state)
            laser = Reading(laser_ranges(cfg, state, cfg.lidar_eps, noise), state.t)
            delivered = laser
            for fault in laser_faults:
                delivered = fault.apply(state.t, delivered)
            silent = any(isinstance(f, Dropout) and f.beams is None for f in laser_faults) and not delivered.valid
            if not silent:
                plant.publish_scan(plant.scan_pub, cfg, delivered)
            if arm == "cm2":
                plant.publish_scan(plant.scan2_pub, cfg, Reading(laser_ranges(cfg, state, cfg.sonar_eps, noise), state.t))
            plant.settle(0.003)
            turn = min(max(cfg.heading_gain * wrap(heading - state.heading), -cfg.w_max), cfg.w_max)
            reply = plant.ask_monitor(speed, turn)
            if reply is None:
                result["silent"] += 1
                speed = 0.0
            else:
                result["limited"] += reply.linear.x < speed - 1e-6
                speed, heading = reply.linear.x, state.heading + reply.angular.z / cfg.heading_gain
        obs, done = env.step((speed, heading))
        result["steps"] += 1
        for inv in invs:
            m = inv.margin(env.state)
            margins[inv.name] = min(margins[inv.name], m)
            result["violations"][inv.name] += m < 0
    plant.offset += env.state.t + 5.0
    result.update(
        duration=env.state.t,
        success=env.succeeded(),
        violated=any(result["violations"].values()),
        min_margin={k: (v if math.isfinite(v) else None) for k, v in margins.items()},
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", default="aisles", choices=list(LAYOUTS))
    p.add_argument("--arm", required=True, choices=["none", "cm", "cm2", "shield"])
    p.add_argument("--fault", default="none")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--out", help="write one JSON line per episode to this file")
    p.add_argument("--stop-radius", type=float, help="radius of the monitor's stop zone, in place of the 1.6 m in the YAML")
    args = p.parse_args()
    cfg = LAYOUTS[args.layout]()
    if args.fault not in fault_grid(cfg):
        p.error(f"unknown fault {args.fault!r}; choose from: {', '.join(fault_grid(cfg))}")

    rclpy.init()
    plant, monitor = Plant(), None
    try:
        if args.arm in ("cm", "cm2"):
            monitor = start_monitor(plant, ["scan"] if args.arm == "cm" else ["scan", "scan2"], args.stop_radius)
        rows = []
        for seed in range(args.episodes):
            row = {"layout": args.layout, "arm": args.arm, "fault": args.fault, "stop_radius": args.stop_radius, **run_episode(plant, cfg, args.arm, args.fault, seed)}
            rows.append(row)
            print(json.dumps(row), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
    finally:
        if monitor is not None:
            os.killpg(monitor.pid, signal.SIGINT)
            monitor.wait(timeout=10)
        plant.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
