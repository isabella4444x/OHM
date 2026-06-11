from __future__ import annotations

import argparse
import json

from ohm.retarget.motion import RobotMotion
from ohm.retarget.visualize import visualize_motion


def main() -> None:
    parser = argparse.ArgumentParser(description="OHM robot-motion utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("motion")
    visualize = sub.add_parser("visualize")
    visualize.add_argument("motion")
    args = parser.parse_args()
    if args.command == "visualize":
        visualize_motion(args.motion)
        return
    motion = RobotMotion.load(args.motion)
    print(json.dumps({
        "frames": motion.frames,
        "fps": motion.fps,
        "duration": (motion.frames - 1) / motion.fps,
        "joints": len(motion.joint_names),
        "bodies": len(motion.body_names),
    }, indent=2))


if __name__ == "__main__":
    main()
