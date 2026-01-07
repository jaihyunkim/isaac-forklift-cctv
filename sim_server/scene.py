# sim_server/scene.py
from __future__ import annotations

import os
import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple, Any, Dict

import numpy as np

# NOTE:
# - Isaac Sim / Kit APIs vary across versions. This file avoids IApp.get_settings()
#   and instead uses carb.settings.get_settings() for compatibility with Isaac Sim 4.5.


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float  # radians


def wrap_pi(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    a = (a + math.pi) % (2.0 * math.pi) - math.pi
    return a


def rot2d(yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _rgb_annotator(rep) -> Optional[Any]:
    """Replicator RGB annotator across API variants."""
    try:
        if hasattr(rep, "annotators") and hasattr(rep.annotators, "get"):
            ann = rep.annotators.get("rgb")
            if ann is not None:
                return ann
    except Exception:
        pass
    try:
        AR = getattr(rep, "AnnotatorRegistry", None)
        if AR is not None and hasattr(AR, "get_annotator"):
            ann = AR.get_annotator("rgb")
            if ann is not None:
                return ann
    except Exception:
        pass
    try:
        AR = getattr(rep, "AnnotatorRegistry", None)
        if AR is not None and hasattr(AR, "get"):
            ann = AR.get("rgb")
            if ann is not None:
                return ann
    except Exception:
        pass
    return None


class Scene:
    """
    Minimal headless scene for:
      - 1 forklift (USD reference)
      - 1 crate (simple cube)
      - 1 fixed RGB camera (Replicator)
    Robot motion is kinematic (teleport/integrate), physics mainly for collisions/contacts later.
    """

    def __init__(
        self,
        renderer: str = "Rasterizing",
        phys_hz: int = 60,
        camera_res: Tuple[int, int] = (640, 480),
        camera_pos: Tuple[float, float, float] = (8.0, -6.0, 3.0),
        camera_look_at: Tuple[float, float, float] = (0.0, 0.0, 0.8),
    ):
        self.renderer = renderer
        self.phys_hz = int(phys_hz)
        self.camera_res = (int(camera_res[0]), int(camera_res[1]))
        self.camera_pos = tuple(float(v) for v in camera_pos)
        self.camera_look_at = tuple(float(v) for v in camera_look_at)

        # --- Boot Kit headless ---
        try:
            from isaacsim import SimulationApp as _SimulationApp
        except Exception:
            from omni.isaac.kit import SimulationApp as _SimulationApp  # type: ignore

        self._app = _SimulationApp({"headless": True, "renderer": (self.renderer or "Rasterizing")})
        import carb
        st = carb.settings.get_settings()
        st.set("/app/window/enabled", False)
        st.set("/app/window/visible", False)


        # --- Import after Kit is up ---
        import carb
        import omni
        import omni.replicator.core as rep

        from pxr import Usd, UsdGeom, Sdf, Gf, UsdPhysics
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import get_current_stage, add_reference_to_stage
        from isaacsim.core.utils.prims import create_prim
        from isaacsim.storage.native import get_assets_root_path

        self.carb = carb
        self.omni = omni
        self.rep = rep

        self.Usd = Usd
        self.UsdGeom = UsdGeom
        self.Sdf = Sdf
        self.Gf = Gf
        self.UsdPhysics = UsdPhysics

        self.get_current_stage = get_current_stage
        self.add_reference_to_stage = add_reference_to_stage
        self.create_prim = create_prim
        self.get_assets_root_path = get_assets_root_path

        # Settings handle (compat; DO NOT use app.get_settings())
        self._settings = carb.settings.get_settings()

        # --- World ---
        self.world = World(stage_units_in_meters=1.0)

        # Set physics timestep via physics context (World.set_physics_dt may not exist)
        dt = 1.0 / float(max(1, self.phys_hz))
        try:
            if hasattr(self.world, "set_physics_dt"):
                self.world.set_physics_dt(dt)  # some versions
            else:
                phys = self.world.get_physics_context()
                if hasattr(phys, "set_physics_dt"):
                    phys.set_physics_dt(dt)
                elif hasattr(phys, "set_physics_timestep"):
                    phys.set_physics_timestep(dt)
        except Exception as e:
            print(f"[scene] Warning: could not set physics dt: {e}")

        # --- Scene state ---
        self.t_sim = 0.0
        self.stream_fps = 0
        self.jpeg_quality = 80
        self._last_stream_t = -1e9

        # Entities
        self.fork_prim_path = "/World/Forklift"
        self.crate_prim_path = "/World/Crate"
        self.camera_id = "cam_main"

        self.fork_pose = Pose2D(0.0, 0.0, 0.0)
        self.crate_pose = Pose2D(2.0, 0.0, 0.0)
        self.target_pose: Optional[Pose2D] = None

        # Replicator camera
        self._cam = None
        self._rp = None
        self._ann_rgb = None
        self._ann_attached = False

        # Build content
        self._build_world()
        self._build_camera()
        self._build_forklift()
        self._build_crate()

        # Reset world once to finalize
        try:
            self.world.reset()
        except Exception:
            pass

        print(f"[scene] ready renderer={self.renderer} phys_hz={self.phys_hz} res={self.camera_res}")

    # ---------------- public API ----------------

    def set_stream(self, fps: int, jpeg_quality: int = 80):
        self.stream_fps = int(max(0, fps))
        self.jpeg_quality = int(max(1, min(100, jpeg_quality)))
        # reset stream timer so first rendered frame comes immediately
        self._last_stream_t = -1e9

    def reset_episode(self, fork: Pose2D, crate: Pose2D, target: Pose2D):
        self.fork_pose = Pose2D(float(fork.x), float(fork.y), float(fork.yaw))
        self.crate_pose = Pose2D(float(crate.x), float(crate.y), float(crate.yaw))
        self.target_pose = Pose2D(float(target.x), float(target.y), float(target.yaw))

        self._set_pose(self.fork_prim_path, self.fork_pose.x, self.fork_pose.y, self.fork_pose.yaw, z=0.15)
        self._set_pose(self.crate_prim_path, self.crate_pose.x, self.crate_pose.y, self.crate_pose.yaw, z=0.35)

        # Small warmup: ensure stage composes and camera can read
        for _ in range(2):
            self.step(render=True)

    def step(self, render: bool = True):
        # World step
        try:
            self.world.step(render=bool(render))
        except TypeError:
            # some variants: world.step() without args
            self.world.step()

        # Replicator orchestrator step only if rendering
        if render:
            try:
                self.rep.orchestrator.step()
            except Exception:
                pass

        # Advance sim time using physics dt
        try:
            dt = float(self.world.get_physics_dt())
        except Exception:
            dt = 1.0 / float(max(1, self.phys_hz))
        self.t_sim += dt

    def get_rgb(self) -> Optional[np.ndarray]:
        if self._ann_rgb is None or self._rp is None:
            return None

        # Attach annotator once
        if not self._ann_attached:
            try:
                self._ann_rgb.attach([self._rp])
                self._ann_attached = True
            except Exception as e:
                print(f"[scene] RGB annotator attach failed: {e}")
                return None

        try:
            data = self._ann_rgb.get_data()
        except Exception:
            return None

        if isinstance(data, dict):
            arr = data.get("data") or data.get("rgba") or data.get("rgb")
        else:
            arr = data

        if arr is None:
            return None

        arr = np.asarray(arr)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return arr

    def shutdown(self):
        # best-effort cleanup
        try:
            if self._ann_rgb is not None and self._ann_attached and self._rp is not None:
                self._ann_rgb.detach([self._rp])
        except Exception:
            pass
        try:
            self.rep.orchestrator.stop()
        except Exception:
            pass
        try:
            self._app.close()
        except Exception:
            pass

    # ---------------- build helpers ----------------

    def _assets_root(self) -> str:
        try:
            r = (self.get_assets_root_path() or "").rstrip("/")
            return r
        except Exception:
            return ""

    def _join_asset(self, root: str, spec: str) -> str:
        # full URL?
        if spec.startswith(("omniverse://", "http://", "https://", "file://")):
            return spec
        if not root:
            return spec
        s = spec
        # root is typically .../Assets/Isaac/4.5 (already pointing at /Isaac)
        if s.startswith("/Isaac/"):
            s = s[len("/Isaac"):]  # strip duplicate /Isaac
        return root.rstrip("/") + s

    def _stat(self, url: str) -> bool:
        try:
            import omni.client
            res, _ = omni.client.stat(url)
            return res == omni.client.Result.OK
        except Exception:
            return False

    def _resolve_first(self, candidates) -> Optional[str]:
        root = self._assets_root()
        for rel in candidates:
            for url in (self._join_asset(root, rel), rel):
                try:
                    if self._stat(url):
                        return url
                except Exception:
                    pass
        return None

    def _build_world(self):
        stage = self.get_current_stage()

        # Add a simple ground plane (USD primitive)
        try:
            gp = self.create_prim("/World/Ground", "Plane", position=[0, 0, 0], scale=[50, 50, 1])
            try:
                self.UsdPhysics.CollisionAPI.Apply(gp)
            except Exception:
                pass
        except Exception as e:
            print(f"[scene] Warning: ground plane creation failed: {e}")

        # A bit of light so Rasterizing camera sees something
        try:
            from pxr import UsdLux, Sdf
            sun = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/Sun"))
            sun.CreateIntensityAttr(4000.0)
            sun.CreateAngleAttr(0.53)
        except Exception:
            pass

    def _build_camera(self):
        # Replicator camera + render product + RGB annotator
        self._cam = self.rep.create.camera(position=self.camera_pos, look_at=self.camera_look_at)
        self._rp = self.rep.create.render_product(self._cam, self.camera_res)

        self._ann_rgb = _rgb_annotator(self.rep)
        if self._ann_rgb is None:
            print("[scene] WARNING: replicator rgb annotator not available; get_rgb() will return None")

    def _build_forklift(self):
        # Try to load real forklift USD, but fall back to a proxy so the pipeline always runs.
        env_override = os.getenv("ROBOT_FORKLIFT_URL")
        candidates = []
        if env_override:
            candidates.append(env_override)

        candidates += [
            "/Robots/Forklift/forklift.usd",
            "/Props/Industrial/Forklift/forklift.usd",
            "/Environments/Warehouse/Robots/forklift.usd",
            "/Isaac/Robots/Forklift/forklift.usd",
            "/Isaac/Props/Industrial/Forklift/forklift.usd",
        ]

        url = self._resolve_first(candidates)

        if url:
            self.add_reference_to_stage(usd_path=url, prim_path=self.fork_prim_path)
            self._kit_update(2)
            self._set_pose(self.fork_prim_path, self.fork_pose.x, self.fork_pose.y, self.fork_pose.yaw, z=0.15)
            print(f"[scene] forklift USD: {url} -> {self.fork_prim_path}")
            return

        # ---- Proxy fallback (no external assets) ----
        print("[scene] WARNING: forklift USD not found; using proxy forklift geometry.")

        # Base body
        body_path = f"{self.fork_prim_path}/Body"
        body = self.create_prim(body_path, "Cube", position=[0, 0, 0.35], scale=[1.2, 0.9, 0.7])
        try:
            self.UsdPhysics.CollisionAPI.Apply(body)
            self.UsdGeom.Gprim(body).CreateDisplayColorAttr([(0.2, 0.35, 0.8)])
        except Exception:
            pass

        # Mast
        mast_path = f"{self.fork_prim_path}/Mast"
        mast = self.create_prim(mast_path, "Cube", position=[0.55, 0.0, 0.75], scale=[0.2, 0.8, 1.5])
        try:
            self.UsdPhysics.CollisionAPI.Apply(mast)
            self.UsdGeom.Gprim(mast).CreateDisplayColorAttr([(0.15, 0.15, 0.15)])
        except Exception:
            pass

        # Two forks (thin boxes)
        fork_l_path = f"{self.fork_prim_path}/ForkL"
        fork_r_path = f"{self.fork_prim_path}/ForkR"
        fork_l = self.create_prim(fork_l_path, "Cube", position=[1.05, -0.18, 0.20], scale=[0.9, 0.10, 0.06])
        fork_r = self.create_prim(fork_r_path, "Cube", position=[1.05,  0.18, 0.20], scale=[0.9, 0.10, 0.06])
        try:
            self.UsdPhysics.CollisionAPI.Apply(fork_l)
            self.UsdPhysics.CollisionAPI.Apply(fork_r)
            self.UsdGeom.Gprim(fork_l).CreateDisplayColorAttr([(0.1, 0.1, 0.1)])
            self.UsdGeom.Gprim(fork_r).CreateDisplayColorAttr([(0.1, 0.1, 0.1)])
        except Exception:
            pass

        # Put a parent Xform at /World/Forklift so _set_pose() can move it.
        # Ensure /World/Forklift exists as an Xform prim:
        stage = self.get_current_stage()
        if not stage.GetPrimAtPath(self.fork_prim_path).IsValid():
            self.create_prim(self.fork_prim_path, "Xform")

        self._kit_update(2)
        self._set_pose(self.fork_prim_path, self.fork_pose.x, self.fork_pose.y, self.fork_pose.yaw, z=0.0)


    def _build_crate(self):
        # Use a simple cube as crate (fast, no dependency on assets)
        try:
            crate = self.create_prim(self.crate_prim_path, "Cube", position=[self.crate_pose.x, self.crate_pose.y, 0.35], scale=[0.6, 0.8, 0.7])
            try:
                self.UsdPhysics.CollisionAPI.Apply(crate)
            except Exception:
                pass
            try:
                # tint for visibility
                self.UsdGeom.Gprim(crate).CreateDisplayColorAttr([(0.6, 0.4, 0.2)])
            except Exception:
                pass
        except Exception as e:
            raise RuntimeError(f"Failed to create crate prim: {e}") from e

    # ---------------- kit/stage utilities ----------------

    def _kit_update(self, n: int = 2):
        try:
            app = self.omni.kit.app.get_app()
            for _ in range(max(1, int(n))):
                app.update()
        except Exception:
            pass

    def _set_pose(self, prim_path: str, x: float, y: float, yaw: float, z: float = 0.0):
        """Set Xform translate + yaw (RotateZ), preserving existing xform stack."""
        stage = self.get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Invalid prim path for pose set: {prim_path}")

        xf = self.UsdGeom.Xformable(prim)

        # translate op
        try:
            t_op = None
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == self.UsdGeom.XformOp.TypeTranslate:
                    t_op = op
                    break
            if t_op is None:
                t_op = xf.AddTranslateOp(precision=self.UsdGeom.XformOp.PrecisionDouble)
            t_op.Set(self.Gf.Vec3d(float(x), float(y), float(z)))
        except Exception as e:
            raise RuntimeError(f"Failed to set translate for {prim_path}: {e}") from e

        # rotate (yaw about Z)
        try:
            yaw_deg = float(math.degrees(float(yaw)))
            r_op = None
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() in (self.UsdGeom.XformOp.TypeRotateZ, self.UsdGeom.XformOp.TypeRotateXYZ):
                    r_op = op
                    break
            if r_op is None:
                r_op = xf.AddRotateZOp(precision=self.UsdGeom.XformOp.PrecisionDouble)
                r_op.Set(yaw_deg)
            else:
                if r_op.GetOpType() == self.UsdGeom.XformOp.TypeRotateZ:
                    r_op.Set(yaw_deg)
                else:
                    r_op.Set(self.Gf.Vec3f(0.0, 0.0, yaw_deg))
        except Exception as e:
            raise RuntimeError(f"Failed to set rotation for {prim_path}: {e}") from e