"""Verify that the follower arm physically moves: command a small pan offset,
read Present_Position before/after, then return home.

Prints measured deltas per joint so a blocked/unpowered joint is obvious.
"""

import argparse
import sys
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM7")
    ap.add_argument("--id", default="so101_follower")
    ap.add_argument("--joint", default="shoulder_pan")
    ap.add_argument("--delta", type=float, default=10.0, help="degrees")
    ap.add_argument("--seconds", type=float, default=2.5)
    args = ap.parse_args()

    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id, max_relative_target=4.0))
    robot.bus.connect()
    try:
        present = robot.bus.sync_read("Present_Position")
        robot.bus.sync_write("Goal_Position", present)
        robot.configure()
        start = robot.bus.sync_read("Present_Position")
        print("start:", {k: round(v, 1) for k, v in start.items()})

        target = dict(start)
        target[args.joint] = start[args.joint] + args.delta
        hz = 20.0
        ticks = int(args.seconds * hz)
        for i in range(1, ticks + 1):
            a = 0.5 - 0.5 * __import__("math").cos(__import__("math").pi * i / ticks)
            cmd = {k: start[k] + (target[k] - start[k]) * a for k in start}
            robot.bus.sync_write("Goal_Position", cmd)
            time.sleep(1 / hz)
        time.sleep(0.6)
        moved = robot.bus.sync_read("Present_Position")
        print("after:", {k: round(v, 1) for k, v in moved.items()})
        print(
            f"delta {args.joint}: commanded {args.delta:+.1f} deg, measured "
            f"{moved[args.joint] - start[args.joint]:+.1f} deg"
        )

        # back home
        src = dict(moved)
        ticks = int(args.seconds * hz)
        for i in range(1, ticks + 1):
            a = 0.5 - 0.5 * __import__("math").cos(__import__("math").pi * i / ticks)
            cmd = {k: src[k] + (start[k] - src[k]) * a for k in src}
            robot.bus.sync_write("Goal_Position", cmd)
            time.sleep(1 / hz)
        time.sleep(0.4)
        home = robot.bus.sync_read("Present_Position")
        print("home:", {k: round(v, 1) for k, v in home.items()})
        return 0
    finally:
        robot.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    sys.exit(main())
