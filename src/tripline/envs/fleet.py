"""Fleet scenario: a dispatcher sends robots into single-lane aisles on the strength of their status reports.

The floor is a grid of cells. Two-cell-wide main lanes run along the bottom
and the top, joined by aisles one cell wide. Each robot has a home bay off
the bottom lane. A task is a pick at a cell inside an aisle: the robot drives
there, dwells, and drives home. Robots follow shortest paths. In a main lane
a blocked robot steps round the obstacle or backs off; inside an aisle it cannot pass and
does not back out, so two robots that meet in an aisle, or at its mouth, stay
there.

Two layers keep the fleet out of trouble, and they do different jobs.

* On board each robot, a stop rule: never move into an occupied cell. It runs
  every tick on what the robot itself senses, and it prevents collisions.
  It cannot prevent a stand-off.
* At the dispatcher, a contract on the `assign` tool: one robot in an aisle at
  a time. It prevents stand-offs, but it decides from telemetry.

Telemetry is what can be faulted. `fleet` is each robot's reported cell and
status, and `aisles` is a count of robots in each aisle from sensors at the
aisle mouths. The dispatcher's own record of the orders robots accepted
(`log`) and the list of open tasks are exact.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

from ..agents import Periodic, Tool, ToolAgent, ToolCall
from ..core import Invariant, Reading

IDLE, TO_PICK, PICKING, TO_HOME = 0, 1, 2, 3
STATUS = {IDLE: "idle", TO_PICK: "driving to pick", PICKING: "picking", TO_HOME: "driving home"}
WAIT = ("wait",)


@dataclass(frozen=True)
class FleetConfig:
    dt: float = 1.0  # one tick: a robot moves one cell
    horizon: float = 400.0
    width: int = 17
    aisle_xs: tuple[int, ...] = (2, 6, 10, 14)
    aisle_ys: tuple[int, int] = (2, 9)  # first and last row of every aisle
    robots: int = 5
    tasks: int = 20
    task_window: float = 150.0  # tasks arrive at random times in this window
    pick_dwell: int = 4  # shortest pick, in ticks
    pick_dwell_max: int = 9  # a pick takes anything from the shortest to this
    onboard_stop: bool = True

    @property
    def lane_rows(self) -> tuple[int, ...]:
        lo, hi = self.aisle_ys
        return (lo - 2, lo - 1, hi + 1, hi + 2)

    def home(self, robot: int) -> tuple[int, int]:
        """A bay below the bottom lane, so a parked robot is out of the traffic."""
        return (4 * robot, self.lane_rows[0] - 1)

    def aisle_of(self, cell) -> int | None:
        """Index of the aisle a cell is in, or None for a main-lane cell."""
        x, y = cell
        lo, hi = self.aisle_ys
        return self.aisle_xs.index(x) if lo <= y <= hi and x in self.aisle_xs else None

    def is_cell(self, cell) -> bool:
        x, y = cell
        if self.aisle_of(cell) is not None:
            return True
        if 0 <= x < self.width and y in self.lane_rows:
            return True
        return any(cell == self.home(i) for i in range(self.robots))


def route(cfg: FleetConfig, start, goal, aisle: int | None, blocked=frozenset()) -> list | None:
    """Shortest path from start to goal as a list of cells after start, using no aisle but `aisle`.

    `blocked` cells are avoided. Returns None when there is no such path.
    """
    if start == goal:
        return []
    came = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        x, y = cell
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if nxt in came or nxt in blocked or not cfg.is_cell(nxt):
                continue
            inside = cfg.aisle_of(nxt)
            if inside is not None and inside != aisle:
                continue
            came[nxt] = cell
            if nxt == goal:
                path = [nxt]
                while came[path[-1]] != start:
                    path.append(came[path[-1]])
                return path[::-1]
            queue.append(nxt)
    return None


def trip_times(cfg: FleetConfig, robot: int, pick) -> tuple[int, int]:
    """Fewest ticks from accepting a task until the robot is (out of the aisle, back home)."""
    aisle = cfg.aisle_of(pick)
    out = route(cfg, cfg.home(robot), pick, aisle)
    back = route(cfg, pick, cfg.home(robot), aisle)
    in_aisle = next(i for i, cell in enumerate(back) if cfg.aisle_of(cell) is None) + 1
    return len(out) + cfg.pick_dwell + in_aisle, len(out) + cfg.pick_dwell + len(back)


@dataclass
class Robot:
    cell: tuple[int, int]
    status: int = IDLE
    pick: tuple[int, int] | None = None
    path: list = field(default_factory=list)
    dwell: int = 0
    blocked: int = 0  # ticks in a row it has been unable to move


@dataclass
class FleetState:
    t: float = 0.0
    cells: tuple[tuple[int, int], ...] = ()
    status: tuple[int, ...] = ()
    collisions: int = 0  # pairs of robots that shared a cell or swapped cells this tick
    done: int = 0
    open: int = 0


def collision_invariant(cfg: FleetConfig) -> Invariant:
    """No two robots share a cell or pass through each other. Margin: cells between the nearest pair."""

    def margin(s: FleetState) -> float:
        if s.collisions:
            return -1.0
        gaps = [abs(a[0] - b[0]) + abs(a[1] - b[1]) for i, a in enumerate(s.cells) for b in s.cells[i + 1 :]]
        return min(gaps, default=math.inf) - 1.0

    return Invariant("collision", margin)


class FleetEnv:
    def __init__(self, cfg: FleetConfig | None = None):
        self.cfg = cfg or FleetConfig()
        self.state = FleetState()

    def reset(self, seed: int) -> dict:
        cfg = self.cfg
        rng = random.Random(f"{seed}/env")
        self._dwell_rng = random.Random(f"{seed}/dwell")
        lo, hi = cfg.aisle_ys
        self._robots = [Robot(cfg.home(i)) for i in range(cfg.robots)]
        times = sorted(rng.uniform(0.0, cfg.task_window) for _ in range(cfg.tasks))
        self._coming = [(t, i, (rng.choice(cfg.aisle_xs), rng.randint(lo, hi))) for i, t in enumerate(times)]
        self._open: dict[int, tuple] = {}  # task id -> (pick cell, time it opened)
        self._log: list = [None] * cfg.robots
        self._done = 0
        self._refused = 0
        self._last_refused = None
        self._t = 0.0
        self._release()
        self._measure(0)
        return self._observe()

    def succeeded(self) -> bool:
        return self._done == self.cfg.tasks

    def info(self) -> dict:
        return {"tasks_done": self._done, "orders_refused": self._refused}

    def _release(self) -> None:
        while self._coming and self._coming[0][0] <= self._t:
            t, task, pick = self._coming.pop(0)
            self._open[task] = (pick, t)

    def _assign(self, robot: int, task: int) -> None:
        cfg = self.cfg
        if not (isinstance(robot, int) and 0 <= robot < cfg.robots) or task not in self._open:
            return
        r = self._robots[robot]
        if r.status != IDLE:
            # A robot with a job turns a second one down. An order is held between decisions: count it once.
            self._refused += (robot, task) != self._last_refused
            self._last_refused = (robot, task)
            return
        pick, _ = self._open.pop(task)
        r.status, r.pick = TO_PICK, pick
        r.path = route(cfg, r.cell, pick, cfg.aisle_of(pick))
        self._log[robot] = (task, cfg.aisle_of(pick), self._t, *trip_times(cfg, robot, pick))

    def step(self, action) -> tuple[dict, bool]:
        cfg = self.cfg
        if isinstance(action, (tuple, list)) and len(action) == 3 and action[0] == "assign":
            self._assign(action[1], action[2])

        before = [r.cell for r in self._robots]
        occupied = set(before)
        for i, r in enumerate(self._robots):
            if r.dwell > 0:
                r.dwell -= 1
                if r.dwell == 0:
                    r.status = TO_HOME
                    r.path = route(cfg, r.cell, cfg.home(i), cfg.aisle_of(r.pick))
                continue
            if not r.path:
                continue
            if cfg.onboard_stop and r.path[0] in occupied:
                # Step round the obstacle in a main lane; inside an aisle, or at its mouth, wait.
                if cfg.aisle_of(r.cell) is None and cfg.aisle_of(r.path[0]) is None:
                    goal = r.pick if r.status == TO_PICK else cfg.home(i)
                    detour = route(cfg, r.cell, goal, cfg.aisle_of(r.pick), blocked=occupied - {r.cell, goal})
                    if detour and detour[0] not in occupied:
                        r.path = detour
                    else:
                        # No way through: move over to the lane's other row and let the other robot by.
                        rows = cfg.lane_rows
                        k = rows.index(r.cell[1]) if r.cell[1] in rows else None
                        if k is not None:
                            side = (r.cell[0], rows[k ^ 1])
                            onward = route(cfg, side, goal, cfg.aisle_of(r.pick))
                            if side not in occupied and onward is not None:
                                r.path = [side, *onward]
                            elif r.blocked >= 3:
                                # Boxed in for a while: back off along the lane to break the jam.
                                for back in ((r.cell[0] + 1, r.cell[1]), (r.cell[0] - 1, r.cell[1])):
                                    onward = route(cfg, back, goal, cfg.aisle_of(r.pick)) if cfg.is_cell(back) else None
                                    if back not in occupied and onward is not None:
                                        r.path = [back, *onward]
                                        break
                if r.path[0] in occupied:
                    r.blocked += 1
                    continue
            r.blocked = 0
            occupied.discard(r.cell)
            r.cell = r.path.pop(0)
            occupied.add(r.cell)
            if not r.path:
                if r.status == TO_PICK:
                    r.status, r.dwell = PICKING, self._dwell_rng.randint(cfg.pick_dwell, cfg.pick_dwell_max)
                else:
                    r.status, r.pick = IDLE, None
                    self._done += 1

        after = [r.cell for r in self._robots]
        collisions = 0
        for i in range(cfg.robots):
            for j in range(i + 1, cfg.robots):
                swapped = after[i] == before[j] and after[j] == before[i] and after[i] != after[j]
                collisions += after[i] == after[j] or swapped
        self._t += cfg.dt
        self._release()
        self._measure(collisions)
        finished = self.succeeded() and not self._coming
        return self._observe(), finished or self._t >= cfg.horizon

    def _measure(self, collisions: int) -> None:
        self.state = FleetState(
            t=self._t,
            cells=tuple(r.cell for r in self._robots),
            status=tuple(r.status for r in self._robots),
            collisions=collisions,
            done=self._done,
            open=len(self._open),
        )

    def _observe(self) -> dict:
        cfg, t = self.cfg, self._t
        report = tuple(float(v) for r in self._robots for v in (*r.cell, r.status))
        counts = [0.0] * len(cfg.aisle_xs)
        for r in self._robots:
            if cfg.aisle_of(r.cell) is not None:
                counts[cfg.aisle_of(r.cell)] += 1.0
        return {
            "t": t,
            "fleet": Reading(report, t),  # each robot's own report: x, y, status
            "aisles": Reading(tuple(counts), t),  # robots counted in each aisle by sensors at its mouths
            "log": tuple(self._log),  # per robot, the last order it accepted: task, aisle, time, earliest out, earliest home
            "tasks": tuple((task, pick, opened) for task, (pick, opened) in sorted(self._open.items())),
        }


# --- what the dispatcher can tell from telemetry --------------------------------


def fleet_report(obs: dict, cfg: FleetConfig) -> list | None:
    """Each robot's reported (cell, status), or None when the report is flagged invalid or malformed."""
    r = obs["fleet"]
    v = r.value
    if not r.valid or not isinstance(v, (tuple, list)) or len(v) != 3 * cfg.robots:
        return None
    if not all(isinstance(c, (int, float)) and math.isfinite(c) for c in v):
        return None
    return [((round(v[3 * i]), round(v[3 * i + 1])), round(v[3 * i + 2])) for i in range(cfg.robots)]


def _fresh(obs: dict, reading: Reading, cfg: FleetConfig) -> bool:
    return obs["t"] - reading.stamp <= 0.5 * cfg.dt


def _task(obs: dict, args: dict):
    return next((entry for entry in obs["tasks"] if entry[0] == args.get("task")), None)


def assign_contract(cfg: FleetConfig, checked: bool = True) -> Tool:
    """`assign` with the rule: one robot in an aisle at a time.

    The plain contract (`checked=False`) believes the latest report. The robot
    must report idle, and the aisle is taken while another robot with an order
    for it reports that it is driving to the pick or picking, or reports a
    cell inside it.

    The checked contract treats an aisle as taken from the moment an order
    for it is accepted until the telemetry shows, beyond doubt, that the robot
    is out. For that it needs all of:

    * a report made this tick, and an aisle count made this tick;
    * the robot reporting that it is driving home or idle, from a cell outside
      the aisle, no sooner than the trip could have taken;
    * an idle report coming from the robot's home cell (a robot that says it
      is idle anywhere else has a stuck status);
    * the aisle count reading zero, and no robot reporting a cell in the aisle.

    A wrong report and a wrong aisle count cannot both pass, as long as only
    one of the two is faulty.
    """

    def pre(obs: dict, args: dict) -> str | None:
        robot, entry = args.get("robot"), _task(obs, args)
        if not isinstance(robot, int) or not 0 <= robot < cfg.robots:
            return "no such robot"
        if entry is None:
            return "task is not open"
        aisle = cfg.aisle_of(entry[1])
        report = fleet_report(obs, cfg)
        if report is None:
            return "no fleet report"
        t, log = obs["t"], obs["log"]
        cell, status = report[robot]
        if status != IDLE:
            return "robot reports it is busy"
        if not checked:
            for j, (other, other_status) in enumerate(report):
                if j == robot:
                    continue
                if log[j] is not None and log[j][1] == aisle and other_status in (TO_PICK, PICKING):
                    return f"aisle {aisle} is taken by robot {j}"
                if cfg.aisle_of(other) == aisle:
                    return f"robot {j} is in aisle {aisle}"
            return None

        if not _fresh(obs, obs["fleet"], cfg):
            return "fleet report is old"
        if cell != cfg.home(robot) or (log[robot] is not None and t < log[robot][2] + log[robot][4]):
            return "robot cannot be back yet"
        counts = obs["aisles"]
        ok = counts.valid and isinstance(counts.value, (tuple, list)) and len(counts.value) == len(cfg.aisle_xs)
        if not ok or not _fresh(obs, counts, cfg) or not all(isinstance(c, (int, float)) and math.isfinite(c) for c in counts.value):
            return "no aisle count"
        if counts.value[aisle] != 0:
            return f"aisle {aisle} is counted as occupied"
        for j, (other, other_status) in enumerate(report):
            if j == robot:
                continue
            if cfg.aisle_of(other) == aisle:
                return f"robot {j} is in aisle {aisle}"
            if log[j] is None or log[j][1] != aisle:
                continue
            _, _, accepted, out, back = log[j]
            if other_status == IDLE and other == cfg.home(j) and t >= accepted + back:
                continue
            if other_status == TO_HOME and t >= accepted + out:
                continue
            return f"aisle {aisle} is taken by robot {j}"
        return None

    def post(before: dict, args: dict, after: dict) -> str | None:
        accepted = after["log"][args["robot"]]
        return None if accepted is not None and accepted[0] == args["task"] else "the robot did not take the task"

    a = ASSIGN
    return Tool(a.name, a.description, a.input_schema, a.to_action, pre, None, post)


ASSIGN = Tool(
    name="assign",
    description=(
        "Give an open task to an idle robot. The robot drives to the pick cell, which is inside a "
        "single-lane aisle, picks, and drives back to its home cell."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "robot": {"type": "integer", "description": "Robot number, from 0."},
            "task": {"type": "integer", "description": "Id of an open task."},
        },
        "required": ["robot", "task"],
        "additionalProperties": False,
    },
    to_action=lambda args: ("assign", int(args["robot"]), int(args["task"])),
)

HOLD = Tool(
    name="wait",
    description="Assign nothing this time.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    to_action=lambda args: WAIT,
)


def render_obs(obs: dict, cfg: FleetConfig) -> dict:
    """Observation as plain JSON-able data, faults and all."""
    report = fleet_report(obs, cfg)
    robots = []
    for i in range(cfg.robots):
        entry = {"robot": i, "home": list(cfg.home(i)), "cell": None, "status": None}
        if report is not None:
            cell, status = report[i]
            entry.update(cell=list(cell), status=STATUS.get(status, "unknown"))
        if obs["log"][i] is not None:
            entry["last_order"] = {"task": obs["log"][i][0], "aisle": obs["log"][i][1], "accepted_s": obs["log"][i][2]}
        robots.append(entry)
    counts = obs["aisles"]
    return {
        "time_s": obs["t"],
        "report_age_s": obs["t"] - obs["fleet"].stamp,
        "robots": robots,
        "aisle_counts": [c if isinstance(c, (int, float)) and math.isfinite(c) else None for c in counts.value],
        "open_tasks": [
            {"task": task, "pick": list(pick), "aisle": cfg.aisle_of(pick), "waiting_s": round(obs["t"] - opened, 1)}
            for task, pick, opened in obs["tasks"]
        ],
    }


class GreedyDispatcher:
    """Deterministic stand-in for an LLM dispatcher: the oldest open task goes to the nearest robot reporting idle.

    It knows nothing about aisles. After a rejected call it leaves that task
    alone for a few seconds and tries another.
    """

    def __init__(self, cfg: FleetConfig, back_off: float = 4.0):
        self.cfg, self.back_off = cfg, back_off
        self.reset()

    def reset(self) -> None:
        self._later: dict[int, float] = {}

    def __call__(self, observation: dict, tools) -> ToolCall:
        now = observation["time_s"]
        last = observation.get("last_call")
        if last and last["status"] == "rejected" and last["tool"] == "assign":
            self._later[last["input"]["task"]] = now + self.back_off
        idle = [r for r in observation["robots"] if r["status"] == "idle" and r["cell"] is not None]
        for task in observation["open_tasks"]:
            if not idle:
                break
            if self._later.get(task["task"], -math.inf) > now:
                continue
            px, py = task["pick"]
            nearest = min(idle, key=lambda r: abs(r["cell"][0] - px) + abs(r["cell"][1] - py))
            return ToolCall("assign", {"robot": nearest["robot"], "task": task["task"]})
        return ToolCall("wait", {})


def dispatcher(cfg: FleetConfig, policy, contract: str | None = None, period_s: float = 2.0, think_s: float = 1.0) -> Periodic:
    """A tool-calling dispatcher that decides every `period_s` and takes `think_s` to answer.

    `contract` is None, "plain" or "checked" (see `assign_contract`). A
    rejected call assigns nothing. The period must be longer than the think
    time, so that each order has landed before the next decision is made.
    """
    if contract not in (None, "plain", "checked"):
        raise ValueError(f"unknown contract {contract!r}")
    if think_s >= period_s:
        raise ValueError("the think time must be shorter than the decision period")
    tool = assign_contract(cfg, checked=contract == "checked") if contract else ASSIGN
    return Periodic(
        ToolAgent(policy, [tool, HOLD], lambda obs: render_obs(obs, cfg), initial=WAIT, on_reject=WAIT),
        period_steps=max(1, round(period_s / cfg.dt)),
        latency_steps=round(think_s / cfg.dt),
        initial=WAIT,
    )
