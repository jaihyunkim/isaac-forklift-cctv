from __future__ import annotations
import os
import io
import json
import time
import math
import queue
import threading
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
from PIL import Image
import zmq

from protocol import EpisodeSpec, ok, err
from scene import Scene, Pose2D, wrap_pi, rot2d


class Metrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.episode_id = 0
        self.started = False
        self.done = False
        self.success = False
        self.fail_reason = None
        self.collision = None

        self.t0_wall = None
        self.t0_sim = 0.0
        self.t_end_sim = 0.0

        self.path_len = 0.0
        self._last_xy = None

        self.steps = 0
        self.wall_step_ms_avg = 0.0
        self._wall_ms_sum = 0.0

    def to_dict(self):
        return {
            "episode_id": self.episode_id,
            "started": self.started,
            "done": self.done,
            "success": self.success,
            "fail_reason": self.fail_reason,
            "collision": self.collision,
            "t_sim": self.t_end_sim if self.done else None,
            "path_length": self.path_len,
            "steps": self.steps,
            "wall_step_ms_avg": self.wall_step_ms_avg,
        }


class Server:
    def __init__(self):
        self.run_id = os.getenv("RUN_ID", "dev_run")
        self.output_dir = Path(os.getenv("OUTPUT_DIR", f"/out/{self.run_id}"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "snapshots").mkdir(parents=True, exist_ok=True)

        renderer = os.getenv("RENDERER", "Rasterizing")
        phys_hz = int(os.getenv("PHYS_HZ", "60"))
        self.scene = Scene(renderer=renderer, phys_hz=phys_hz)

        self.metrics = Metrics()
        self.spec = EpisodeSpec()

        # Command state (v, w)
        self.cmd_v = 0.0
        self.cmd_w = 0.0

        # Episode params
        self._episode_spec = EpisodeSpec()
        self._max_sim_s = 20.0
        self._episode_t0_sim = 0.0
        self._episode_counter = 0

        # ZMQ
        self.pub_ep = os.getenv("ZMQ_PUB", "tcp://0.0.0.0:5556")
        self.rep_ep = os.getenv("ZMQ_REP", "tcp://0.0.0.0:5557")
        self.ctx = zmq.Context.instance()

        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.bind(self.pub_ep)

        self.rep = self.ctx.socket(zmq.REP)
        self.rep.bind(self.rep_ep)

        self.poller = zmq.Poller()
        self.poller.register(self.rep, zmq.POLLIN)

        # Frame queue
        self.frame_q: "queue.Queue[tuple[bytes, bytes]]" = queue.Queue(maxsize=4)

        # Threads
        self.stop_flag = threading.Event()
        self.t_pub = threading.Thread(target=self._pub_loop, daemon=True)

        # Controller loop settings
        self.stream_fps = int(os.getenv("STREAM_FPS", "5"))
        self.jpeg_quality = int(os.getenv("JPEG_QUALITY", "80"))
        self.scene.set_stream(self.stream_fps, self.jpeg_quality)

        # For deterministic randomization
        self._rng = np.random.default_rng(0)

        print(f"[server] RUN_ID={self.run_id} OUTPUT_DIR={self.output_dir}")
        print(f"[server] REP {self.rep_ep}  PUB {self.pub_ep}")
        print(f"[server] renderer={renderer} phys_hz={phys_hz} stream_fps={self.stream_fps}")

    # ---------------- ZMQ pub ----------------

    def _pub_loop(self):
        while not self.stop_flag.is_set():
            try:
                meta, jpg = self.frame_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self.pub.send_multipart([b"camera", meta, jpg])
            except Exception:
                pass

    # ---------------- snapshots / encoding ----------------

    def _encode_jpeg(self, arr: np.ndarray) -> bytes:
        img = Image.fromarray(arr.astype(np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(self.jpeg_quality))
        return buf.getvalue()

    def _save_snapshot(self, tag: str) -> Optional[str]:
        arr = self.scene.get_rgb()
        if arr is None:
            return None
        p = self.output_dir / "snapshots" / f"ep{self.metrics.episode_id:04d}_{tag}.jpg"
        Image.fromarray(arr.astype(np.uint8)).save(p, format="JPEG", quality=int(self.jpeg_quality))
        return str(p)

    # ---------------- episode math ----------------

    def _sample_pose(self, xy_min, xy_max, yaw_min, yaw_max) -> Pose2D:
        x = float(self._rng.uniform(xy_min[0], xy_max[0]))
        y = float(self._rng.uniform(xy_min[1], xy_max[1]))
        yaw = float(self._rng.uniform(yaw_min, yaw_max))
        return Pose2D(x, y, yaw)

    def _compute_target_from_crate(self, crate: Pose2D, approach_dist: float) -> Pose2D:
        # Approach along negative X of crate frame
        R = rot2d(crate.yaw)
        offset = R @ np.array([-approach_dist, 0.0], dtype=np.float64)
        tx = float(crate.x + offset[0])
        ty = float(crate.y + offset[1])
        tyaw = float(crate.yaw)  # align with crate yaw
        return Pose2D(tx, ty, tyaw)

    def _check_success(self) -> bool:
        tgt = self.scene.target_pose
        if tgt is None:
            return False
        f = self.scene.fork_pose
        dx = f.x - tgt.x
        dy = f.y - tgt.y
        dyaw = wrap_pi(f.yaw - tgt.yaw)
        return (dx*dx + dy*dy) <= (self._episode_spec.success_pos_eps ** 2) and abs(dyaw) <= self._episode_spec.success_yaw_eps

    # ---------------- metrics ----------------

    def _save_metrics(self):
        p = self.output_dir / f"metrics_ep{self.metrics.episode_id:04d}.json"
        tmp = self.metrics.to_dict()
        tmp["target_pose"] = None if self.scene.target_pose is None else vars(self.scene.target_pose)
        tmp["fork_pose_end"] = vars(self.scene.fork_pose)
        tmp["crate_pose"] = None  # could expose later
        with p.open("w") as f:
            json.dump(tmp, f, indent=2)

    # ---------------- main sim tick ----------------

    def _tick(self):
        # Decide whether to render this tick
        render = False
        fps = self.scene.stream_fps
        if fps > 0:
            period = 1.0 / float(fps)
            if (self.scene.t_sim - self.scene._last_stream_t) >= period:
                render = True

        # Kinematic integrate (diff-drive abstraction)
        dt = float(self.scene.world.get_physics_dt())
        f = self.scene.fork_pose
        f.x += self.cmd_v * math.cos(f.yaw) * dt
        f.y += self.cmd_v * math.sin(f.yaw) * dt
        f.yaw = wrap_pi(f.yaw + self.cmd_w * dt)
        self.scene.fork_pose = f
        self.scene._set_pose(self.scene.fork_prim_path, f.x, f.y, f.yaw, z=0.15)

        # Step sim
        t0 = time.time()
        self.scene.step(render=render)
        wall_ms = (time.time() - t0) * 1000.0

        # Metrics
        self.metrics.steps += 1
        self.metrics._wall_ms_sum += wall_ms
        self.metrics.wall_step_ms_avg = self.metrics._wall_ms_sum / float(self.metrics.steps)

        # Path length (2D)
        xy = (f.x, f.y)
        if self.metrics._last_xy is not None:
            dx = xy[0] - self.metrics._last_xy[0]
            dy = xy[1] - self.metrics._last_xy[1]
            self.metrics.path_len += math.sqrt(dx*dx + dy*dy)
        self.metrics._last_xy = xy

        # Stream frame if we rendered
        if render:
            arr = self.scene.get_rgb()
            if arr is not None:
                meta = {
                    "camera_id": self.scene.camera_id,
                    "t_sim": self.scene.t_sim,
                    "shape": list(arr.shape),
                    "format": "jpeg",
                    "episode_id": self.metrics.episode_id,
                }
                try:
                    jpg = self._encode_jpeg(arr)
                    self.frame_q.put_nowait((json.dumps(meta).encode("utf-8"), jpg))
                    self.scene._last_stream_t = self.scene.t_sim
                except queue.Full:
                    pass

        # Episode completion checks
        if self.metrics.started and not self.metrics.done:
            t_ep = self.scene.t_sim - self._episode_t0_sim
            if self._check_success():
                self.metrics.done = True
                self.metrics.success = True
                self.metrics.t_end_sim = t_ep
                self._save_metrics()
                self._save_snapshot("end")
            elif t_ep >= float(self._max_sim_s):
                self.metrics.done = True
                self.metrics.success = False
                self.metrics.fail_reason = "timeout"
                self.metrics.t_end_sim = t_ep
                self._save_metrics()
                self._save_snapshot("fail")

    # ---------------- REP handler ----------------

    def _handle_reset(self, data: Dict[str, Any]) -> Dict[str, Any]:
        seed = int(data.get("seed", int(time.time()) % 1000000))
        self._rng = np.random.default_rng(seed)

        spec = EpisodeSpec(
            seed=seed,
            crate_xy_min=tuple(data.get("crate_xy_min", self.spec.crate_xy_min)),
            crate_xy_max=tuple(data.get("crate_xy_max", self.spec.crate_xy_max)),
            crate_yaw_min=float(data.get("crate_yaw_min", self.spec.crate_yaw_min)),
            crate_yaw_max=float(data.get("crate_yaw_max", self.spec.crate_yaw_max)),
            fork_xy_min=tuple(data.get("fork_xy_min", self.spec.fork_xy_min)),
            fork_xy_max=tuple(data.get("fork_xy_max", self.spec.fork_xy_max)),
            fork_yaw_min=float(data.get("fork_yaw_min", self.spec.fork_yaw_min)),
            fork_yaw_max=float(data.get("fork_yaw_max", self.spec.fork_yaw_max)),
            approach_dist=float(data.get("approach_dist", self.spec.approach_dist)),
            success_pos_eps=float(data.get("success_pos_eps", self.spec.success_pos_eps)),
            success_yaw_eps=float(data.get("success_yaw_eps", self.spec.success_yaw_eps)),
            max_sim_s=float(data.get("max_sim_s", self.spec.max_sim_s)),
        )
        self._episode_spec = spec
        self._max_sim_s = spec.max_sim_s

        crate = self._sample_pose(spec.crate_xy_min, spec.crate_xy_max, spec.crate_yaw_min, spec.crate_yaw_max)
        fork = self._sample_pose(spec.fork_xy_min, spec.fork_xy_max, spec.fork_yaw_min, spec.fork_yaw_max)
        target = self._compute_target_from_crate(crate, spec.approach_dist)

        self._episode_counter += 1
        self.metrics.reset()
        self.metrics.episode_id = self._episode_counter
        self.metrics.started = True
        self.metrics.t0_wall = time.time()

        self.cmd_v = 0.0
        self.cmd_w = 0.0

        self.scene.reset_episode(fork=fork, crate=crate, target=target)
        self._episode_t0_sim = self.scene.t_sim
        self.metrics._last_xy = (fork.x, fork.y)

        self._save_snapshot("start")

        return ok(
            episode_id=self.metrics.episode_id,
            seed=seed,
            target_pose=vars(target),
            fork_pose=vars(fork),
            crate_pose=vars(crate),
        )

    def _handle_rep(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        op = (msg.get("op") or "").lower()
        data = msg.get("data") or {}

        if op == "ping":
            return ok(t_sim=self.scene.t_sim, episode_id=self.metrics.episode_id)

        if op == "shutdown":
            self.stop_flag.set()
            return ok()

        if op == "set_stream":
            fps = int(data.get("fps", self.stream_fps))
            q = int(data.get("jpeg_quality", self.jpeg_quality))
            self.stream_fps = fps
            self.jpeg_quality = q
            self.scene.set_stream(fps=fps, jpeg_quality=q)
            return ok(stream_fps=fps, jpeg_quality=q)

        if op == "reset_episode":
            return self._handle_reset(data)

        if op == "set_cmd":
            try:
                self.cmd_v = float(data.get("lin_vel", 0.0))
                self.cmd_w = float(data.get("ang_vel", 0.0))
            except Exception:
                return err("bad_cmd")
            return ok()

        if op == "stop":
            self.metrics.done = True
            self.metrics.success = False
            self.metrics.fail_reason = "stopped"
            self.metrics.t_end_sim = self.scene.t_sim - self._episode_t0_sim
            self._save_metrics()
            self._save_snapshot("fail")
            return ok()

        if op == "get_metrics":
            return ok(metrics=self.metrics.to_dict())

        if op == "snapshot":
            tag = str(data.get("tag", "snap"))
            p = self._save_snapshot(tag)
            return ok(path=p)

        return err("bad_op", op=op)

    def run(self):
        print("[server] READY (waiting for reset_episode from controller)")

        self.t_pub.start()

        try:
            while not self.stop_flag.is_set():
                # REP (non-blocking)
                socks = dict(self.poller.poll(timeout=0))
                if self.rep in socks:
                    try:
                        msg = self.rep.recv_json()
                        reply = self._handle_rep(msg)
                        self.rep.send_json(reply)
                    except Exception as e:
                        try:
                            self.rep.send_json(err("rep_exception", detail=str(e)))
                        except Exception:
                            pass

                # Tick sim continuously (cheap if render is rare)
                self._tick()

                # Tiny sleep to avoid pegging CPU when stream_fps=0
                if self.scene.stream_fps <= 0:
                    time.sleep(0.005)

        finally:
            self.stop_flag.set()
            try:
                self.t_pub.join(timeout=1.0)
            except Exception:
                pass
            try:
                self.pub.close(0)
                self.rep.close(0)
                self.ctx.term()
            except Exception:
                pass
            self.scene.shutdown()
            print("[server] shutdown complete")


if __name__ == "__main__":
    Server().run()
