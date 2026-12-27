"""Camera captures of a task's layouts, for building and checking the vision perception (Phase 6). Runs on the instance.

    python -m phd_cap.harness.capture tasks/T1/task.py --out ~/captures [--seed 1] [--epochs 5]
        [--width 1280 --height 720] [--hold 10] [--probes] [--looks] [--surveys]

For each epoch it resets ``yam_arena_rec`` to the layout a run with ``--seed`` has in that epoch (inspect-robots'
``derive_seed``, so the parts are shifted and turned as in that run), holds the arms at the ready pose for ``--hold``
steps and saves every camera's frame at the render size, as PNG, with ``meta.json``: each camera's pose and
intrinsics, each object's exact state (centre, orientation, bounds) and the seconds each held step took. The seeds are
development seeds: never 0, whose layouts are the evaluated ones.

``--looks`` also moves the nearer arm above each loose part, its gripper straight down at ``LOOK_HEIGHT`` above the
table, so its wrist camera looks down at the part from about 20 cm, and saves the frames (``look-<part>-e<epoch>``).
``--surveys`` moves each arm above the middle of its half of the table the same way (``survey-<arm>-e<epoch>``): what a
wrist camera sees of half the table, with no arm in the way. The poses come from yam_arena's IK.

``--probes`` also puts each loose part, one at a time, at three places inside each container (its middle, near its
front wall and near its back wall, front being the robot's side) in the first epoch's layout, and saves the frames
after it settles: what the top camera sees of a part in the bin. The states in ``meta.json`` say where it ended up.

One task per process: a second task file in the same Kit app would need a second scene.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

PROBE_MARGIN = 0.04  # m: a probe near a wall puts the part's centre this far inside it
PROBE_HOLD = 20  # steps for a probed part to fall and settle
SPOTS = ("middle", "front", "back")  # where a probe puts a part in a container: front is the robot's side
LOOK_HEIGHT = 0.15  # m: the TCP above the table in a look, as high as the arms reach straight down over their half
SURVEY_XY = {"left": (0.22, 0.15), "right": (0.22, -0.15)}  # where each arm looks down at its half of the table
MOVE_STEPS = 40  # steps to move an arm to a look and back (2 s at 20 Hz)


def look_joints(arm: str, x: float, y: float, table_top: float) -> np.ndarray | None:
    """The arm's joints with its TCP at (x, y) and LOOK_HEIGHT above the table, gripper straight down, or None when
    it does not reach (yam_arena's IK, within 3 mm and 3 degrees)."""
    from yam_arena import ik, station
    from yam_arena.constants import READY
    from yam_arena.demo import grip_rotation

    target = (x, y, table_top + LOOK_HEIGHT)
    q, position_error, rotation_error = ik.solve(
        target, ik.matrix_to_quat_xyzw(grip_rotation(0.0)), READY, base_pos=station.BASES[arm]
    )
    return q if position_error <= 0.003 and np.degrees(rotation_error) <= 3 else None


def states_json(states: Any) -> dict[str, dict[str, list[float]]]:
    """Each object's state as plain lists: centre, orientation (x, y, z, w), bounds."""
    return {
        name: {"pos": s.pos.tolist(), "quat_xyzw": s.quat_xyzw.tolist(), "low": s.low.tolist(), "high": s.high.tolist()}
        for name, s in states.items()
    }


def frames_json(frames: Any) -> dict[str, dict[str, Any]]:
    """Each camera's pose and intrinsics (the image's size is the PNG's)."""
    return {
        name: {"pos": f.pos.tolist(), "rot_xyzw_ros": f.rot_xyzw.tolist(), "k": f.k.tolist()}
        for name, f in frames.items()
    }


def run_embodiment_args(task_file: Path) -> dict[str, Any]:
    """The embodiment options a CaP run of this task gets (``harness.experiments``, from tasks/experiments.toml): the
    jitter, control rate and observation size, so a capture's layouts are a run's."""
    from phd_cap.harness import experiments

    return dict(experiments.resolve(experiments.load(), task_file.parent.name, "cap").embodiment_args)


def probe_shifts(part: dict[str, list[float]], box: dict[str, list[float]]) -> dict[str, np.ndarray]:
    """How far to move ``part`` (its state's bounds) to sit in ``box`` at its middle, near its front wall and near its
    back wall, just above its floor: the shift of the part's bounding-box centre."""
    low, high = np.array(part["low"]), np.array(part["high"])
    blow, bhigh = np.array(box["low"]), np.array(box["high"])
    centre, half = (low + high) / 2, (high - low) / 2
    middle = (blow + bhigh) / 2
    floor = blow[2] + 0.01 + half[2]  # the box's lowest point plus its floor and a small drop
    front = blow[0] + PROBE_MARGIN + half[0]
    back = bhigh[0] - PROBE_MARGIN - half[0]
    spots = dict(zip(SPOTS, (middle[0], front, back), strict=True))
    return {name: np.array([x, middle[1], floor]) - centre for name, x in spots.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task_file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--hold", type=int, default=10, help="steps at the ready pose before the frames")
    parser.add_argument("--probes", action="store_true", help="also put each part inside each container")
    parser.add_argument("--looks", action="store_true", help="also look down at each part with a wrist camera")
    parser.add_argument("--surveys", action="store_true", help="also look down at each half of the table")
    args = parser.parse_args(argv)
    if args.seed == 0:
        parser.error("seed 0 gives the evaluated layouts: capture development seeds only")

    import cv2
    from inspect_robots.rollout import derive_seed
    from inspect_robots.scene import Scene
    from inspect_robots.types import Action
    from inspect_robots_yam.packing import pack
    from yam_arena.constants import READY

    from phd_cap.harness.embodiment import YamArenaRecEmbodiment, live_states

    task = args.task_file.parent.name  # tasks/T1/task.py -> T1
    run_args = run_embodiment_args(args.task_file)
    emb = YamArenaRecEmbodiment(task=str(args.task_file), frame_width=args.width, frame_height=args.height, **run_args)
    env_id = emb.info.environment_id
    ready = Action(data=pack(np.r_[READY, 1.0], np.r_[READY, 1.0]))  # both arms at the ready pose, grippers open
    from yam_arena import station

    def sweep(arm: str, start: np.ndarray, end: np.ndarray) -> None:
        """Move one arm from joints ``start`` to ``end`` in MOVE_STEPS steps, the other at the ready pose."""
        for f in np.linspace(0, 1, MOVE_STEPS):
            q = np.r_[(1 - f) * start + f * end, 1.0]
            arms = {"left": np.r_[READY, 1.0], "right": np.r_[READY, 1.0], arm: q}
            emb.step(Action(data=pack(arms["left"], arms["right"])))

    def look(arm: str, x: float, y: float, folder: Path, extra: dict[str, Any]) -> bool:
        q = look_joints(arm, x, y, station.TABLE_TOP)
        if q is None:
            return False
        sweep(arm, np.asarray(READY, float), q)
        for _ in range(args.hold):
            emb.step(Action(data=pack(*(np.r_[q, 1.0] if a == arm else np.r_[READY, 1.0] for a in ("left", "right")))))
        save(folder, {**extra, "look": {"arm": arm, "tcp": [x, y, station.TABLE_TOP + LOOK_HEIGHT]}})
        sweep(arm, q, np.asarray(READY, float))
        return True

    scene = Scene(id=task, instruction="")
    out = args.out / task / f"{args.width}x{args.height}"

    def hold(steps: int) -> list[float]:
        seconds = []
        for _ in range(steps):
            start = time.perf_counter()
            emb.step(ready)
            seconds.append(time.perf_counter() - start)
        return seconds

    def save(folder: Path, extra: dict[str, Any]) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        frames = emb.frames()
        for name, frame in frames.items():
            cv2.imwrite(str(folder / f"{name}.png"), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
        meta = {
            "task": task,
            "task_revision": emb.info.environment_revision,
            "cameras": frames_json(frames),
            "objects": states_json(live_states(env_id)),
            "free": list(emb.task.free_objects),
            **extra,
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    for epoch in range(args.epochs):
        trial_seed = derive_seed(args.seed, None, epoch)
        start = time.perf_counter()
        emb.reset(scene, seed=trial_seed)
        reset_s = time.perf_counter() - start
        seconds = hold(args.hold)
        where = {"seed": args.seed, "epoch": epoch, "trial_seed": trial_seed}
        save(out / f"seed{args.seed}-e{epoch}", {**where, "reset_s": reset_s, "step_s": seconds})
        step = f", step {np.median(seconds[2:] or seconds):.3f} s" if seconds else ""
        print(f"{task} seed {args.seed} e{epoch}: reset {reset_s:.1f} s{step}")
        if args.surveys:
            for arm, (x, y) in SURVEY_XY.items():
                if not look(arm, x, y, out / f"survey-{arm}-e{epoch}", where):
                    print(f"  survey {arm}: out of reach")
        if args.looks:
            states = live_states(env_id)
            for part in emb.task.free_objects:
                x, y = (float(v) for v in states[part].pos[:2])
                arms = sorted(station.BASES, key=lambda a: abs(station.BASES[a][1] - y))  # the nearer arm first
                if not any(look(arm, x, y, out / f"look-{part}-e{epoch}", where) for arm in arms):
                    print(f"  look at {part}: out of reach")

    if args.probes:  # in the first epoch's layout, which each reset gives again
        trial_seed = derive_seed(args.seed, None, 0)
        where = {"seed": args.seed, "epoch": 0, "trial_seed": trial_seed}
        emb.reset(scene, seed=trial_seed)
        states = states_json(live_states(env_id))
        boxes = [name for name in emb.task.names if name not in emb.task.free_objects]
        for part, box in product(emb.task.free_objects, boxes):
            for spot, shift in probe_shifts(states[part], states[box]).items():
                emb.reset(scene, seed=trial_seed)
                move(emb, part, shift)
                hold(PROBE_HOLD)
                save(out / f"probe-{part}-{box}-{spot}", {**where, "probe": [part, box, spot]})
            print(f"{task} probes: {part} in {box}")
    return 0


def move(emb: Any, name: str, shift: np.ndarray) -> None:
    """Shift a loose object's pose by ``shift`` (m, world frame) and stop it, as harness.jitter writes its turns."""
    torch, base = emb._torch, emb._base
    obj = base.scene[name]
    pose = obj.data.root_pose_w.torch.clone()
    pose[:, :3] += torch.tensor(shift, dtype=pose.dtype, device=pose.device)
    obj.write_root_pose_to_sim_index(root_pose=pose)
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(obj.data.default_root_vel.torch))


if __name__ == "__main__":
    sys.exit(main())
