"""Record five fixed views of one simulation sample without advancing physics.

Construct after the native environment's first reset and call ``warmup`` before
``capture``. Rendering, annotators, and CPU video encoding are playback-only;
this helper never changes an action, reset, visibility, or physics property.
"""

from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path
import select
import subprocess
import time
import uuid

import numpy as np
from PIL import Image, ImageDraw


ROLE_COLORS = {"target": (68, 255, 94), "blocker": (255, 68, 72)}
# Task OBB vertices are ordered by the three bits of their corner index.
OBB_EDGES = np.array([(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if i < (i ^ bit)])


def _draw_role_boxes(frame, boxes, world_to_view, projection, clipping_range):
    """Project world OBB edges into a rendered image, clipping before division."""
    if not boxes:
        return frame
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    height, width = frame.shape[:2]
    stroke = max(2, round(height / 240))
    near, far = clipping_range
    for role, corners in boxes.items():
        view = np.column_stack((corners, np.ones(8))) @ world_to_view
        clip = view @ projection
        x, y, _, w = clip.T
        depth = -view[:, 2]
        planes = np.column_stack((w + x, w - x, w + y, w - y, depth - near, far - depth))
        first, last = planes[OBB_EDGES].transpose(1, 0, 2)
        entering = (first < 0) & (last >= 0)
        leaving = (first >= 0) & (last < 0)
        crossings = np.divide(first, first - last, out=np.zeros_like(first), where=entering | leaving)
        start = np.where(entering, crossings, 0).max(axis=1)
        end = np.where(leaving, crossings, 1).min(axis=1)
        visible = (start <= end) & ~((first < 0) & (last < 0)).any(axis=1)
        endpoints = clip[OBB_EDGES[visible]]
        fraction = np.column_stack((start[visible], end[visible]))
        points = endpoints[:, :1] + fraction[..., None] * (endpoints[:, 1:] - endpoints[:, :1])
        ndc = points[..., :2] / points[..., 3:4]
        pixels = np.rint((ndc * [0.5, -0.5] + 0.5) * [width - 1, height - 1]).astype(int)
        lines = [tuple(segment.flatten()) for segment in pixels]
        for line in lines:
            draw.line(line, fill=(22, 27, 34), width=stroke + 2)
        for line in lines:
            draw.line(line, fill=ROLE_COLORS[role], width=stroke)
    return np.array(image)


class _VideoWriter:
    """Bounded raw-RGB pipe to the bundled CPU ffmpeg executable."""

    def __init__(self, executable, path, resolution, fps):
        self.path, self.frames = Path(path), 0
        self.stderr_path = self.path.with_suffix(".ffmpeg.log")
        self._stderr = self.stderr_path.open("wb")
        width, height = resolution
        command = [
            executable, "-hide_banner", "-loglevel", "warning", "-nostdin", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "18", "-threads", "2", "-filter_threads", "1",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path),
        ]
        self._process = None
        try:
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                             stderr=self._stderr, bufsize=0)
            os.set_blocking(self._process.stdin.fileno(), False)
        except BaseException:
            if self._process is not None:
                self._process.kill()
                self._process.wait(timeout=5.0)
            self._stderr.close()
            raise

    def _error(self, message):
        self._stderr.flush()
        with self.stderr_path.open("rb") as stream:
            stream.seek(max(0, self.stderr_path.stat().st_size - 4096))
            detail = stream.read().decode("utf-8", errors="replace").strip()
        return RuntimeError(f"{message}: {self.path}" + (f"\n{detail}" if detail else ""))

    def append(self, frame):
        process = self._process
        if process is None or process.poll() is not None:
            raise self._error("Video encoder stopped before accepting a frame")
        data = memoryview(frame).cast("B")
        deadline = time.monotonic() + 20.0
        try:
            while data:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([], [process.stdin], [], max(0, remaining))[1]:
                    raise self._error("Video encoder did not accept a frame within 20 seconds")
                try:
                    written = os.write(process.stdin.fileno(), data)
                except BlockingIOError:
                    continue
                if written <= 0:
                    raise self._error("Video encoder accepted an empty write")
                data = data[written:]
        except (BrokenPipeError, OSError) as error:
            raise self._error("Video encoder pipe failed") from error
        self.frames += 1

    def close(self):
        process = self._process
        if process is None:
            return
        self._process = None
        success = False
        try:
            try:
                process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                code = process.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.0)
                raise self._error("Video encoder timed out while finalizing")
            if code:
                raise self._error(f"Video encoder exited with status {code}")
            success = True
        finally:
            self._stderr.close()
            if success and self.stderr_path.stat().st_size == 0:
                self.stderr_path.unlink()


class MultiViewCameras:
    """Five independent RGB products, sampled together after one render call.

    ``resolution`` is ``(width, height)`` with even dimensions. ``fps`` describes
    the caller's simulation-time capture cadence; it does not pace simulation.
    Zooms keep exactly the original camera transforms and change focal length.
    """

    VIEW_NAMES = ("perspective", "shelf_right", "perspective_zoom", "shelf_right_zoom", "shelf_top")

    def __init__(self, env, out_dir, fps, resolution, zoom):
        import imageio_ffmpeg
        import omni.replicator.core as rep
        from pxr import Gf, Usd, UsdGeom

        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video fps must be finite and positive.")
        if (len(resolution) != 2 or any(isinstance(value, bool) or not isinstance(value, int)
                                      or value < 2 or value % 2 for value in resolution)):
            raise ValueError("Video resolution must contain two positive even integer dimensions.")
        if not math.isfinite(zoom) or zoom < 1.0:
            raise ValueError("Video zoom must be finite and at least 1.")
        self.env = env.unwrapped
        self.resolution, self.fps, self.zoom = tuple(resolution), float(fps), float(zoom)
        self.output_dir = Path(out_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session = f"multiview_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        self._root = f"/World/{self.session}"
        self._stage = self.env.sim.stage
        self._products, self._annotators, self._writers = [], [], []
        self._camera_params, self._calibrations = [], []
        self._views = []
        self._scenes, self._scene = [], None
        self._closed, self._warmed_up, self._warmup_renders = False, False, 0
        self.frame_count = 0
        self._ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        try:
            if self.env.sim.render_mode.value < self.env.sim.RenderMode.PARTIAL_RENDERING.value:
                raise RuntimeError("Multiview recording requires --enable_cameras before AppLauncher.")
            UsdGeom.Xform.Define(self._stage, self._root)
            viewer = self.env.cfg.viewer
            source = UsdGeom.Camera.Get(self._stage, viewer.cam_prim_path)
            if source:
                perspective = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(source.GetPrim())
                optics = {
                    name: getattr(source, f"Get{name}Attr")().Get()
                    for name in ("FocalLength", "HorizontalAperture", "VerticalAperture",
                                 "HorizontalApertureOffset", "VerticalApertureOffset", "FocusDistance", "FStop")
                }
                clipping = source.GetClippingRangeAttr().Get()
                self._source = viewer.cam_prim_path
            else:
                eye, target = Gf.Vec3d(*viewer.eye), Gf.Vec3d(*viewer.lookat)
                if viewer.origin_type == "env":
                    origin = self.env.scene.env_origins[viewer.env_index].detach().cpu().tolist()
                    eye, target = eye + Gf.Vec3d(*origin), target + Gf.Vec3d(*origin)
                elif viewer.origin_type != "world":
                    raise RuntimeError("A valid viewport camera is required for asset-relative viewer poses.")
                perspective = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
                optics = dict(FocalLength=24.0, HorizontalAperture=24.0,
                              VerticalAperture=24.0 * resolution[1] / resolution[0],
                              HorizontalApertureOffset=0.0, VerticalApertureOffset=0.0,
                              FocusDistance=1.0, FStop=0.0)
                clipping = Gf.Vec2f(0.01, 1000.0)
                self._source = "viewer configuration (camera prim unavailable)"

            index = int(viewer.env_index)
            origin = self.env.scene.env_origins[index].detach().cpu().tolist()
            shelf_position = self.env.scene["shelf"].data.root_link_pose_w[index, :3].detach().cpu().tolist()
            mirror_y = shelf_position[1]
            self._mirror_y = mirror_y
            eye = perspective.ExtractTranslation()
            forward = perspective.TransformDir(Gf.Vec3d(0, 0, -1))
            up = perspective.TransformDir(Gf.Vec3d(0, 1, 0))
            reflected_eye = Gf.Vec3d(eye[0], 2 * mirror_y - eye[1], eye[2])
            reflected_forward, reflected_up = Gf.Vec3d(forward[0], -forward[1], forward[2]), Gf.Vec3d(up[0], -up[1], up[2])
            reflected = Gf.Matrix4d().SetLookAt(
                reflected_eye, reflected_eye + reflected_forward, reflected_up).GetInverse()
            rules = getattr(self.env, "spawn_rules", self.env.cfg.spawn_rules)
            x0, x1 = (float(value) + origin[0] for value in rules.x_range)
            y0, y1 = (float(value) + origin[1] for value in rules.y_range)
            shelf_top, ceiling = float(rules.shelf_top) + origin[2], float(rules.ceiling) + origin[2]
            if not x0 < x1 or not y0 < y1 or not shelf_top < ceiling:
                raise ValueError("Top camera requires ordered measured shelf bounds and ceiling.")
            top_eye = Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2,
                              ceiling - min(0.005, (ceiling - shelf_top) * 0.1))
            top_target = Gf.Vec3d(top_eye[0], top_eye[1], shelf_top)
            top = Gf.Matrix4d().SetLookAt(top_eye, top_target, Gf.Vec3d(-1, 0, 0)).GetInverse()
            # Screen right is +Y and screen up is -X. USD apertures are tenths
            # of a world unit; fitting both spans prevents top-view cropping.
            top_width = 1.06 * max(y1 - y0, (x1 - x0) * resolution[0] / resolution[1])
            self._top_volume = dict(x_range=[x0, x1], y_range=[y0, y1], shelf_top=shelf_top, ceiling=ceiling)

            for name, transform, magnification in zip(
                    self.VIEW_NAMES, (perspective, reflected, perspective, reflected, top), (1, 1, zoom, zoom, 1)):
                path = f"{self._root}/{name}"
                camera = UsdGeom.Camera.Define(self._stage, path)
                camera.AddTransformOp().Set(transform)
                if name == "shelf_top":
                    camera.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
                    camera.CreateHorizontalApertureAttr(top_width * 10.0)
                    camera.CreateVerticalApertureAttr(top_width * resolution[1] / resolution[0] * 10.0)
                    camera.CreateClippingRangeAttr(Gf.Vec2f(0.0001, ceiling - shelf_top + 0.1))
                else:
                    camera.CreateProjectionAttr(UsdGeom.Tokens.perspective)
                    for attribute, value in optics.items():
                        if value is not None:
                            getattr(camera, f"Create{attribute}Attr")(value * magnification if attribute == "FocalLength" else value)
                    camera.CreateClippingRangeAttr(clipping)
                product = rep.create.render_product(path, resolution=self.resolution)
                self._products.append(product)
                product_path = product if isinstance(product, str) else product.path
                annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
                self._annotators.append(annotator)
                annotator.attach([product_path])
                camera_params = rep.AnnotatorRegistry.get_annotator("CameraParams")
                self._camera_params.append(camera_params)
                camera_params.attach([product_path])
                self._views.append(dict(
                    name=name, camera_path=path,
                    projection="orthographic" if name == "shelf_top" else "perspective",
                    zoom=float(magnification), transform_world=np.asarray(transform).tolist(),
                    clipping_range=list(camera.GetClippingRangeAttr().Get()),
                    focal_length=float(camera.GetFocalLengthAttr().Get()),
                    horizontal_aperture=float(camera.GetHorizontalApertureAttr().Get()),
                    vertical_aperture=float(camera.GetVerticalApertureAttr().Get()),
                ))
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(str(cleanup_error))
            raise

    @property
    def metadata(self):
        return dict(session=self.session, source_camera=self._source, resolution=list(self.resolution),
                    fps=self.fps, zoom=self.zoom, frame_count=self.frame_count,
                    warmup_renders=self._warmup_renders, synchronized_views=True,
                    mirror_plane_world_y=self._mirror_y,
                    obb_overlay_rgb={role: list(color) for role, color in ROLE_COLORS.items()},
                    top_working_volume=dict(self._top_volume),
                    views=deepcopy(self._views), scenes=deepcopy(self._scenes))

    def _frames(self):
        frames = []
        width, height = self.resolution
        for name, annotator in zip(self.VIEW_NAMES, self._annotators):
            frame = np.asarray(annotator.get_data())
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[:2] != (height, width) or frame.shape[2] not in (3, 4):
                raise ValueError(f"Camera {name} returned {frame.shape}/{frame.dtype}; expected uint8 RGB(A) {height}x{width}.")
            frames.append(np.ascontiguousarray(frame[..., :3]))
        return frames

    def _read_camera_calibrations(self):
        calibrations = []
        for annotator, view in zip(self._camera_params, self._views):
            result = annotator.get_data()
            world_to_view = np.asarray(result.get("cameraViewTransform"), dtype=np.float64)
            projection = np.asarray(result.get("cameraProjection"), dtype=np.float64)
            if (world_to_view.size != 16 or projection.size != 16
                    or not np.isfinite(world_to_view).all() or not np.isfinite(projection).all()):
                raise ValueError(f"Camera calibration unavailable for {view['name']}.")
            # Replicator's Gf matrices multiply row vectors. Its projection already
            # accounts for the render product's aspect ratio and camera lens.
            world_to_view = world_to_view.reshape(4, 4)
            projection = projection.reshape(4, 4)
            view["world_to_view"] = world_to_view.tolist()
            view["projection_matrix"] = projection.tolist()
            calibrations.append((world_to_view, projection, view["clipping_range"]))
        return calibrations

    def warmup(self):
        """Initialize all five annotators with render-only frames, never physics."""
        if self._closed:
            raise RuntimeError("Multiview cameras are closed.")
        last_error = None
        for attempt in range(12):
            self.env.sim.render()
            self._warmup_renders += 1
            try:
                self._frames()
                if attempt >= 2:
                    self._calibrations = self._read_camera_calibrations()
                    self._warmed_up = True
                    return
            except ValueError as error:
                last_error = error
        raise RuntimeError("Multiview RGB annotators did not initialize after 12 render-only frames.") from last_error

    def _start_scene(self, generation):
        self.finish_scene()
        if self._scenes and generation <= self._scenes[-1]["scene_generation"]:
            raise ValueError("A finalized scene cannot be reopened; scene_generation must increase.")
        relative = Path(f"scene_{generation:04d}")
        directory = self.output_dir / relative
        # Refuse to overwrite files from an earlier recording or another owner.
        directory.mkdir(exist_ok=False)
        self._scene = dict(scene_generation=generation, directory=relative.as_posix(),
                           first_frame=self.frame_count, frame_count=0, encoding_complete=False,
                           views=[dict(name=name, filename=(relative / f"{name}.mp4").as_posix(), frame_count=0)
                                  for name in self.VIEW_NAMES])
        self._scenes.append(self._scene)
        try:
            for view in self._scene["views"]:
                self._writers.append(_VideoWriter(self._ffmpeg, self.output_dir / view["filename"],
                                                  self.resolution, self.fps))
        except BaseException as error:
            self._scene["error"] = str(error)
            try:
                self.finish_scene()
            except Exception as cleanup_error:
                error.add_note(str(cleanup_error))
            raise

    def capture(self, scene_generation, boxes):
        """Save a synchronized frame; segment only when the shared scene ID changes.

        Return the global zero-based frame index. Early episode resets retaining
        the same scene ID keep using the current five clips.
        """
        if self._closed or not self._warmed_up:
            raise RuntimeError("Call warmup() before capturing with open multiview cameras.")
        if isinstance(scene_generation, bool) or not isinstance(scene_generation, int) or scene_generation < 0:
            raise ValueError("scene_generation must be a nonnegative Python integer.")
        self.env.sim.render()
        frames = [_draw_role_boxes(frame, boxes, *calibration)
                  for frame, calibration in zip(self._frames(), self._calibrations)]
        if self._scene is None or self._scene["scene_generation"] != scene_generation:
            self._start_scene(scene_generation)
        try:
            for writer, frame, view in zip(self._writers, frames, self._scene["views"]):
                writer.append(frame)
                view["frame_count"] = writer.frames
        except BaseException as error:
            self._scene["error"] = str(error)
            raise
        self._scene["frame_count"] += 1
        self.frame_count += 1
        return self.frame_count - 1

    def finish_scene(self):
        """Finalize active clips without destroying cameras; safe to call again.

        The returned manifest and ``metadata.scenes`` retain completed counts
        after writer cleanup, including when a recording ends mid-scene.
        """
        if self._scene is None:
            return deepcopy(self._scenes[-1]) if self._scenes else None
        scene, writers = self._scene, self._writers
        self._scene, self._writers = None, []
        errors = []
        for writer, view in zip(writers, scene["views"]):
            try:
                writer.close()
            except Exception as error:
                errors.append(str(error))
            view["frame_count"] = writer.frames
        scene["encoding_complete"] = (not errors and "error" not in scene
                                       and len(writers) == len(self.VIEW_NAMES)
                                       and all(view["frame_count"] == scene["frame_count"] for view in scene["views"]))
        if errors:
            scene["error"] = "\n".join(filter(None, [scene.get("error"), *errors]))
            raise RuntimeError("Multiview scene finalization failed:\n" + scene["error"])
        return deepcopy(scene)

    def close(self):
        if self._closed:
            return
        self._closed = True
        errors = []
        try:
            self.finish_scene()
        except Exception as error:
            errors.append(str(error))
        for annotators in (self._annotators, self._camera_params):
            for annotator, product in zip(annotators, self._products):
                try:
                    annotator.detach([product if isinstance(product, str) else product.path])
                except Exception as error:
                    errors.append(str(error))
        for product in self._products:
            try:
                if hasattr(product, "destroy"):
                    product.destroy()
                elif isinstance(product, str):
                    self._stage.RemovePrim(product)
            except Exception as error:
                errors.append(str(error))
        if self._stage.GetPrimAtPath(self._root):
            self._stage.RemovePrim(self._root)
        if errors:
            raise RuntimeError("Multiview cleanup failed:\n" + "\n".join(errors))

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup_error:
            if error is None:
                raise
            error.add_note(str(cleanup_error))
        return False
