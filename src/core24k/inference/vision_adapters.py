"""Adapters from authorized image bytes to native identity and pose features.

The adapters reuse already-loaded, checksum-verified vision runtimes. They do
not download model weights or silently select among multiple detected people.
"""
from __future__ import annotations

from typing import Any


class AuraFaceIdentityFeatureExtractor:
    """Bridge YuNetAuraFacePipeline to the image resolver's feature protocol."""

    def __init__(
        self,
        pipeline: Any,
        *,
        cv2_module: Any | None = None,
        numpy_module: Any | None = None,
        face_index: int | None = None,
        min_confidence: float = 0.8,
    ) -> None:
        if cv2_module is None:
            try:
                import cv2 as cv2_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if numpy_module is None:
            try:
                import numpy as numpy_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        self._pipeline = pipeline
        self._cv2 = cv2_module
        self._np = numpy_module
        self._face_index = face_index
        self._min_confidence = min_confidence

    def extract_identity_features(self, image_bytes: bytes) -> Any:
        if not isinstance(image_bytes, bytes) or not image_bytes:
            raise ValueError("identity reference must contain image bytes")
        encoded = self._np.frombuffer(image_bytes, dtype=self._np.uint8)
        image = self._cv2.imdecode(encoded, self._cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError("identity reference could not be decoded")
        observation = self._pipeline.extract(
            image, face_index=self._face_index,
            min_confidence=self._min_confidence,
        )
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to create native identity tensors") from exc
        return torch.tensor(
            observation.embedding, dtype=torch.float32
        ).reshape(1, 512)


class WholeBodyPoseFeatureExtractor:
    """Bridge an already-loaded standardized ONNX pose runtime to native tensors."""

    def __init__(
        self,
        runtime: Any,
        *,
        cv2_module: Any | None = None,
        numpy_module: Any | None = None,
        person_index: int | None = None,
    ) -> None:
        if cv2_module is None:
            try:
                import cv2 as cv2_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if numpy_module is None:
            try:
                import numpy as numpy_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if person_index is not None and person_index < 0:
            raise ValueError("person_index must be non-negative")
        self._runtime = runtime
        self._cv2 = cv2_module
        self._np = numpy_module
        self._person_index = person_index

    def extract_pose_keypoints(self, image_bytes: bytes) -> Any:
        if not isinstance(image_bytes, bytes) or not image_bytes:
            raise ValueError("pose reference must contain image bytes")
        encoded = self._np.frombuffer(image_bytes, dtype=self._np.uint8)
        image = self._cv2.imdecode(encoded, self._cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError("pose reference could not be decoded")
        observations = self._runtime.estimate(image)
        if not observations:
            raise ValueError("no person detected in pose reference")
        if self._person_index is None:
            if len(observations) != 1:
                raise ValueError("multiple people detected; provide an explicit person_index")
            selected = observations[0]
        else:
            if self._person_index >= len(observations):
                raise IndexError("person_index is outside the detected people")
            selected = observations[self._person_index]
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to create native pose tensors") from exc
        values = self._np.asarray(selected.keypoints, dtype=self._np.float32)
        if values.ndim != 2 or values.shape[1] != 3 or not self._np.isfinite(values).all():
            raise ValueError("pose runtime returned malformed keypoints")
        return torch.from_numpy(values.copy()).unsqueeze(0)



class WholeBodyPoseLandmarkExtractor:
    """Adapt native image tensors to normalized COCO body landmarks."""

    _COCO17 = {
        "left_shoulder": 5,
        "right_shoulder": 6,
        "left_hip": 11,
        "right_hip": 12,
        "left_knee": 13,
        "right_knee": 14,
        "left_ankle": 15,
        "right_ankle": 16,
    }

    def __init__(
        self,
        runtime: Any,
        *,
        cv2_module: Any | None = None,
        numpy_module: Any | None = None,
        person_index: int | None = None,
    ) -> None:
        if cv2_module is None:
            try:
                import cv2 as cv2_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if numpy_module is None:
            try:
                import numpy as numpy_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if person_index is not None and (type(person_index) is not int or person_index < 0):
            raise ValueError("person_index must be a non-negative integer")
        self._runtime = runtime
        self._cv2 = cv2_module
        self._np = numpy_module
        self._person_index = person_index

    def extract_landmarks(self, image: Any) -> dict[str, tuple[float, float, float]]:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for native body landmarks") from exc
        if not isinstance(image, torch.Tensor) or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("body landmark input must be an RGB [3,H,W] tensor")
        values = image.detach().to(device="cpu", dtype=torch.float32).numpy()
        if not self._np.isfinite(values).all():
            raise ValueError("body landmark image contains non-finite values")
        rgb = self._np.rint(self._np.clip(self._np.transpose(values, (1, 2, 0)), 0, 1) * 255).astype(self._np.uint8)
        bgr = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR)
        observations = self._runtime.estimate(bgr)
        if not observations:
            raise ValueError("no person detected for body geometry")
        if self._person_index is None:
            if len(observations) != 1:
                raise ValueError("multiple people detected; explicit person_index is required")
            selected = observations[0]
        else:
            if self._person_index >= len(observations):
                raise IndexError("person_index is outside the detected people")
            selected = observations[self._person_index]
        points = selected.keypoints
        if len(points) < 17:
            raise ValueError("body geometry requires at least 17 COCO body keypoints")
        result = {
            name: tuple(float(value) for value in points[index])
            for name, index in self._COCO17.items()
        }
        left_shoulder = points[5]
        right_shoulder = points[6]
        left_hip = points[11]
        right_hip = points[12]
        result["neck"] = (
            (float(left_shoulder[0]) + float(right_shoulder[0])) / 2,
            (float(left_shoulder[1]) + float(right_shoulder[1])) / 2,
            min(float(left_shoulder[2]), float(right_shoulder[2])),
        )
        result["pelvis"] = (
            (float(left_hip[0]) + float(right_hip[0])) / 2,
            (float(left_hip[1]) + float(right_hip[1])) / 2,
            min(float(left_hip[2]), float(right_hip[2])),
        )
        return result



class PrivateVideoPoseSequenceLoader:
    """Decode a tenant-owned MP4 in a bounded ffmpeg process and infer frame poses."""

    def __init__(
        self,
        *,
        assets: Any,
        pose_runtime: Any,
        ffmpeg_path: str | None = None,
        bubblewrap_path: str | None = None,
        person_index: int | None = None,
        max_video_bytes: int = 32 * 1024 * 1024,
        max_source_frames: int = 120,
        max_duration_seconds: int = 30,
        timeout_seconds: float = 30.0,
    ) -> None:
        import shutil

        bubblewrap = shutil.which(bubblewrap_path or "bwrap")
        if bubblewrap is None:
            raise RuntimeError("Bubblewrap is required to decode untrusted pose-sequence videos")
        if ffmpeg_path is None:
            try:
                import imageio_ffmpeg
                ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError as exc:
                raise RuntimeError("install the images extra for bounded MP4 decoding") from exc
        if not ffmpeg_path:
            raise FileNotFoundError("configured ffmpeg executable is unavailable")
        from pathlib import Path
        resolved_ffmpeg = (
            str(Path(ffmpeg_path).resolve())
            if Path(ffmpeg_path).is_file()
            else shutil.which(ffmpeg_path)
        )
        if resolved_ffmpeg is None:
            raise FileNotFoundError("configured ffmpeg executable is unavailable")
        if person_index is not None and (type(person_index) is not int or person_index < 0):
            raise ValueError("person_index must be a non-negative integer")
        if type(max_video_bytes) is not int or not 1024 <= max_video_bytes <= 32 * 1024 * 1024:
            raise ValueError("max_video_bytes must be between 1 KiB and 32 MiB")
        if type(max_source_frames) is not int or not 2 <= max_source_frames <= 120:
            raise ValueError("max_source_frames must be between 2 and 120")
        if type(max_duration_seconds) is not int or not 1 <= max_duration_seconds <= 30:
            raise ValueError("max_duration_seconds must be between 1 and 30")
        if not 1 <= float(timeout_seconds) <= 60:
            raise ValueError("ffmpeg timeout must be between 1 and 60 seconds")
        self._assets = assets
        self._pose_runtime = pose_runtime
        self._ffmpeg = resolved_ffmpeg
        self._bubblewrap = bubblewrap
        self._person_index = person_index
        self._max_video_bytes = max_video_bytes
        self._max_source_frames = max_source_frames
        self._max_duration_seconds = max_duration_seconds
        self._timeout_seconds = float(timeout_seconds)

    def load_pose_sequence(
        self,
        reference_id: str,
        *,
        tenant_id: str,
        profile_id: str,
        frames: int,
        principal_context: Any,
    ) -> Any:
        import subprocess
        import tempfile
        from pathlib import Path

        import numpy as np
        import torch

        from core24k.auth.session import PrincipalContext
        from core24k.storage.private_assets import AssetKind

        if not isinstance(principal_context, PrincipalContext):
            raise PermissionError("verified principal context is required for pose-sequence assets")
        if principal_context.tenant.tenant_id != tenant_id:
            raise PermissionError("pose-sequence tenant does not match authenticated context")
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise PermissionError("pose-sequence profile scope is required")
        if not isinstance(reference_id, str) or not reference_id.strip() or len(reference_id) > 128:
            raise ValueError("invalid pose-sequence asset ID")
        if type(frames) is not int or not 2 <= frames <= 128:
            raise ValueError("requested pose frame count must be between 2 and 128")
        record, content = self._assets.read_private_asset(
            reference_id, principal_context,
            expected_kind=AssetKind.POSE_SEQUENCE,
        )
        if (
            record.tenant_id != tenant_id
            or record.profile_id != profile_id
            or record.owner_subject != principal_context.principal.user_id
            or record.media_type != "video/mp4"
            or len(content) > self._max_video_bytes
        ):
            raise PermissionError("pose-sequence asset is private or unavailable")
        width = int(self._pose_runtime.manifest.input_width)
        height = int(self._pose_runtime.manifest.input_height)
        if not 32 <= width <= 512 or not 32 <= height <= 512:
            raise ValueError("pose model dimensions are outside the video decoder budget")
        frame_bytes = width * height * 3
        output_limit = frame_bytes * self._max_source_frames
        if output_limit > 96 * 1024 * 1024:
            raise ValueError("pose-sequence decode budget exceeds 96 MiB")

        with tempfile.TemporaryDirectory(prefix="24k-pose-sequence-") as directory:
            input_path = Path(directory) / "sequence.mp4"
            input_path.write_bytes(content)
            input_path.chmod(0o600)
            sandbox = [
                self._bubblewrap,
                "--die-with-parent", "--new-session",
                "--unshare-user", "--unshare-pid", "--unshare-uts",
                "--unshare-ipc", "--unshare-net",
                "--uid", "0", "--gid", "0", "--cap-drop", "ALL",
                "--ro-bind", "/usr", "/usr",
            ]
            for system_path in (Path("/lib"), Path("/lib64")):
                if system_path.exists() and not system_path.is_symlink():
                    sandbox.extend(["--ro-bind", str(system_path), str(system_path)])
            sandbox.extend(["--dir", "/etc"])
            ld_cache = Path("/etc/ld.so.cache")
            if ld_cache.is_file():
                sandbox.extend(["--ro-bind", str(ld_cache), "/etc/ld.so.cache"])
            sandbox.extend([
                "--dev", "/dev", "--proc", "/proc",
                "--dir", "/input", "--ro-bind", directory, "/input",
                "--tmpfs", "/tmp", "--chmod", "555", "/tmp",
            ])
            ffmpeg_inside = self._ffmpeg
            if not self._ffmpeg.startswith("/usr/"):
                sandbox.extend(["--dir", "/opt", "--ro-bind", self._ffmpeg, "/opt/ffmpeg"])
                ffmpeg_inside = "/opt/ffmpeg"
            sandbox.extend([
                "--chdir", "/input", "--clearenv",
                "--setenv", "PATH", "/usr/bin",
                ffmpeg_inside, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-protocol_whitelist", "file,pipe",
                "-i", "/input/sequence.mp4", "-map", "0:v:0",
                "-t", str(self._max_duration_seconds),
                "-vf",
                (
                    "fps=4,"
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
                ),
                "-frames:v", str(self._max_source_frames),
                "-an", "-sn", "-dn", "-threads", "1",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ])
            try:
                decoded = subprocess.run(
                    sandbox, check=True, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, timeout=self._timeout_seconds,
                    cwd="/", env={}, close_fds=True,
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("pose-sequence decode exceeded its time budget") from exc
            except subprocess.CalledProcessError as exc:
                raise ValueError("pose-sequence MP4 could not be decoded") from exc

        raw = decoded.stdout
        if not raw or len(raw) > output_limit or len(raw) % frame_bytes:
            raise ValueError("pose-sequence decoder returned invalid or oversized frames")
        decoded_count = len(raw) // frame_bytes
        if decoded_count < 1:
            raise ValueError("pose sequence contains no decodable frames")
        selected_indices = np.linspace(
            0, decoded_count - 1, num=frames, dtype=np.int64,
        )
        keypoint_frames = []
        previous_center = None
        cv2 = self._pose_runtime.cv2

        def torso_center(observation: Any):
            points = np.asarray(observation.keypoints, dtype=np.float32)
            if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 17:
                raise ValueError("pose runtime returned invalid keypoints")
            torso = points[[5, 6, 11, 12]]
            visible = torso[torso[:, 2] >= 0.1]
            if len(visible) < 2:
                raise ValueError("pose frame has insufficient torso confidence")
            return visible[:, :2].mean(axis=0)

        for index in selected_indices:
            start = int(index) * frame_bytes
            rgb = np.frombuffer(raw[start:start + frame_bytes], dtype=np.uint8).reshape(
                height, width, 3,
            )
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            observations = self._pose_runtime.estimate(bgr)
            if not observations:
                raise ValueError("a pose-sequence frame contains no detected person")
            if previous_center is None:
                if self._person_index is None:
                    if len(observations) != 1:
                        raise ValueError("multiple people in the first pose frame require an explicit person_index")
                    selected = observations[0]
                else:
                    if self._person_index >= len(observations):
                        raise ValueError("selected person is absent from the first pose frame")
                    selected = observations[self._person_index]
            else:
                ranked = [
                    (float(np.linalg.norm(torso_center(item) - previous_center)), item)
                    for item in observations
                ]
                distance, selected = min(ranked, key=lambda item: item[0])
                if distance > 0.5:
                    raise ValueError("pose-sequence subject tracking became ambiguous")
            points = np.asarray(selected.keypoints, dtype=np.float32)
            if (
                points.ndim != 2 or points.shape[1] != 3
                or points.shape[0] < 17 or not np.isfinite(points).all()
            ):
                raise ValueError("pose runtime returned invalid keypoints")
            previous_center = torso_center(selected)
            keypoint_frames.append(points)
        if len({item.shape for item in keypoint_frames}) != 1:
            raise ValueError("pose keypoint topology changed between frames")
        return torch.from_numpy(np.stack(keypoint_frames, axis=0)).unsqueeze(0)
