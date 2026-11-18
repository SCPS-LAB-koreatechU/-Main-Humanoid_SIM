"""Send an arm trajectory (scripts/arm_trajectory.py JSON) to the BHL board's
bhl_commander and log what the joints actually did.

Run with the board's ROS environment (same ROS_DOMAIN_ID, default 77):
  source ~/bhl_onboard_ws/env.sh
  ros2 service call /bhl_lowlevel/enable std_srvs/srv/SetBool '{data: true}'
  python3 deploy/send_arm_trajectory.py data/take2_arms_16_46_a03.json --log logs/run.npz

--dry-run prints the goal without sending. Ctrl-C cancels the goal; the board then
holds the last target (and damps after 1 s if nothing else is sent).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ACTION = "/arms_controller/follow_joint_trajectory"


def to_duration(t: float) -> Duration:
  sec = int(t)
  return Duration(sec=sec, nanosec=int(round((t - sec) * 1e9)))


class Sender(Node):
  def __init__(self, names: list[str]):
    super().__init__("bhl_arm_trajectory_sender")
    self.names = names
    self.client = ActionClient(self, FollowJointTrajectory, ACTION)
    self.log_t: list[float] = []
    self.log_q: list[list[float]] = []
    self.t0: float | None = None
    self.create_subscription(JointState, "/bhl/joint_states", self._on_js, 50)

  def _on_js(self, msg: JointState) -> None:
    if self.t0 is None:
      return
    idx = {n: i for i, n in enumerate(msg.name)}
    if all(n in idx for n in self.names):
      self.log_t.append(time.monotonic() - self.t0)
      self.log_q.append([msg.position[idx[n]] for n in self.names])


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("trajectory", type=Path)
  ap.add_argument("--log", type=Path, help="save commanded vs measured to .npz")
  ap.add_argument("--dry-run", action="store_true")
  args = ap.parse_args()

  traj = json.loads(args.trajectory.read_text())
  names, times, pos = traj["joint_names"], traj["times"], traj["positions"]
  print(f"{args.trajectory.name}: {len(names)} joints, {len(times)} points, "
        f"{times[-1]:.1f} s (amplitude {traj['amplitude']}, vmax {traj['vmax']})")
  if args.dry_run:
    for k in (0, len(times) // 2, len(times) - 1):
      print(f"  t={times[k]:6.2f}s", np.round(pos[k], 3).tolist())
    return 0

  goal = FollowJointTrajectory.Goal()
  goal.trajectory = JointTrajectory(joint_names=names)
  goal.trajectory.points = [
    JointTrajectoryPoint(positions=p, time_from_start=to_duration(t))
    for t, p in zip(times, pos)
  ]

  rclpy.init()
  node = Sender(names)
  if not node.client.wait_for_server(timeout_sec=5.0):
    print(f"no action server at {ACTION} (board running? same ROS_DOMAIN_ID?)")
    return 2
  fut = node.client.send_goal_async(goal)
  rclpy.spin_until_future_complete(node, fut)
  handle = fut.result()
  if handle is None or not handle.accepted:
    print("goal rejected (is the board ACTIVE? see the commander log)")
    return 3
  node.t0 = time.monotonic()
  print("goal accepted, running... (Ctrl-C cancels)")
  res_fut = handle.get_result_async()
  code = 0
  try:
    rclpy.spin_until_future_complete(node, res_fut)
    res = res_fut.result().result
    print(f"result: error_code={res.error_code} {res.error_string}")
    code = 0 if res.error_code == 0 else 4
  except KeyboardInterrupt:
    print("cancelling goal")
    rclpy.spin_until_future_complete(node, handle.cancel_goal_async(), timeout_sec=2.0)
    code = 130

  if node.log_t:
    t = np.array(node.log_t)
    q = np.array(node.log_q)
    T = np.array(times)
    P = np.array(pos)
    # Commanded reference at the measurement times (motion part only; the lead-in
    # ramp starts from wherever the arm was).
    m = t >= T[0]
    ref = np.stack([np.interp(t[m], T, P[:, j]) for j in range(len(names))], 1)
    err = np.degrees(np.abs(q[m] - ref))
    print("tracking error vs plan [deg]  mean / p95 / max per joint:")
    for j, n in enumerate(names):
      print(f"  {n:34s} {err[:, j].mean():5.1f} / {np.percentile(err[:, j], 95):5.1f}"
            f" / {err[:, j].max():5.1f}")
    if args.log:
      args.log.parent.mkdir(parents=True, exist_ok=True)
      np.savez(args.log, t=t, q=q, plan_t=T, plan_q=P, names=np.array(names))
      print(f"wrote {args.log}")
  node.destroy_node()
  rclpy.shutdown()
  return code


if __name__ == "__main__":
  sys.exit(main())
