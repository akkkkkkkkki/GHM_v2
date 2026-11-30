"""Lazy HOT3D-v3 VRS frame I/O shared by packaging and HaMeR encoding.

The URI keeps packaged HDF5 files self-describing without materializing every
undistorted frame as a PNG.  A URI has the form::

    hot3d-vrs:///abs/recording.vrs?timestamp_ns=...&stream_id=214-1
        &calibration=online&focal=608.1&rotate_cw=1

Only the official HOT3D/Project Aria API performs image decoding and camera
warping.  Imports are intentionally lazy so ordinary dataset loading does not
need ``projectaria_tools`` unless one of these URIs is actually read.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from threading import Lock
import types
from urllib.parse import parse_qs, quote, unquote, urlencode, urlparse

import numpy as np


HOT3D_VRS_SCHEME = "hot3d-vrs"


@dataclass(frozen=True)
class Hot3DVrsFrameSpec:
    vrs_path: Path
    timestamp_ns: int
    stream_id: str = "214-1"
    calibration: str = "online"
    focal: float | None = None
    rotate_cw: bool = True


def is_hot3d_vrs_uri(value: str | Path) -> bool:
    return str(value).startswith(f"{HOT3D_VRS_SCHEME}://")


def make_hot3d_vrs_uri(spec: Hot3DVrsFrameSpec) -> str:
    vrs_path = spec.vrs_path.expanduser().resolve()
    query: dict[str, str] = {
        "timestamp_ns": str(int(spec.timestamp_ns)),
        "stream_id": str(spec.stream_id),
        "calibration": str(spec.calibration),
        "rotate_cw": "1" if spec.rotate_cw else "0",
    }
    if spec.focal is not None:
        query["focal"] = format(float(spec.focal), ".12g")
    return f"{HOT3D_VRS_SCHEME}://{quote(str(vrs_path))}?{urlencode(query)}"


def parse_hot3d_vrs_uri(value: str | Path) -> Hot3DVrsFrameSpec | None:
    text = str(value)
    if not is_hot3d_vrs_uri(text):
        return None
    parsed = urlparse(text)
    # With an absolute POSIX path, urlparse places the quoted path in netloc
    # for ``scheme:///...`` variants and in path for ``scheme://%2F...``.
    encoded_path = parsed.netloc + parsed.path
    vrs_path = Path(unquote(encoded_path))
    query = parse_qs(parsed.query, strict_parsing=True)

    def one(name: str, default: str | None = None) -> str:
        values = query.get(name)
        if not values:
            if default is None:
                raise ValueError(f"HOT3D VRS URI is missing {name!r}: {text}")
            return default
        if len(values) != 1:
            raise ValueError(f"HOT3D VRS URI repeats {name!r}: {text}")
        return values[0]

    timestamp_ns = int(one("timestamp_ns"))
    if timestamp_ns < 0:
        raise ValueError(f"HOT3D timestamp must be non-negative: {text}")
    calibration = one("calibration", "online").strip().lower()
    if calibration not in {"online", "factory"}:
        raise ValueError(f"Unsupported HOT3D calibration={calibration!r}: {text}")
    focal_text = one("focal", "")
    focal = float(focal_text) if focal_text else None
    if focal is not None and focal <= 0:
        raise ValueError(f"HOT3D target focal must be positive: {text}")
    rotate_text = one("rotate_cw", "1").strip().lower()
    if rotate_text not in {"0", "1", "false", "true"}:
        raise ValueError(f"Invalid rotate_cw value: {text}")
    return Hot3DVrsFrameSpec(
        vrs_path=vrs_path,
        timestamp_ns=timestamp_ns,
        stream_id=one("stream_id", "214-1"),
        calibration=calibration,
        focal=focal,
        rotate_cw=rotate_text in {"1", "true"},
    )


def se3_to_matrix(transform) -> np.ndarray:
    """Convert a Project Aria SE3 to a float32 homogeneous matrix."""
    if hasattr(transform, "to_matrix"):
        matrix = np.asarray(transform.to_matrix(), dtype=np.float32)
    else:
        raise TypeError(f"Expected Project Aria SE3, got {type(transform)!r}")
    if matrix.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 SE3 matrix, got {matrix.shape}")
    return matrix


def calibration_to_k(calibration) -> np.ndarray:
    fx, fy = np.asarray(calibration.get_focal_lengths(), dtype=np.float32)
    cx, cy = np.asarray(calibration.get_principal_point(), dtype=np.float32)
    return np.asarray(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def rotate_k_cw(k: np.ndarray, source_height: int) -> np.ndarray:
    """Rotate pinhole intrinsics with ``np.rot90(image, k=-1)``."""
    k = np.asarray(k, dtype=np.float32)
    if k.shape != (3, 3):
        raise ValueError(f"Expected K shape (3,3), got {k.shape}")
    return np.asarray(
        [
            [k[1, 1], 0.0, float(source_height - 1) - k[1, 2]],
            [0.0, k[0, 0], k[0, 2]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


class AriaVrsSequenceReader:
    """One cached official HOT3D Aria reader for a recording."""

    def __init__(self, vrs_path: str | Path, calibration: str = "online") -> None:
        try:
            from data_loaders.AriaDataProvider import AriaDataProvider
        except ImportError as exc:
            # The current checkout vendors the official HOT3D provider through
            # HandInfra. Load only its lightweight hot3d_utils package instead
            # of importing HandInfra's broad datasets package (which pulls in
            # unrelated optional toolkits such as DexYCB).
            provider_dir = (
                Path(__file__).resolve().parents[1]
                / "third_party/HandInfra/lib/datasets/hot3d_utils"
            )
            package_name = "_genhand_hot3d_utils"
            if not (provider_dir / "AriaDataProvider.py").is_file():
                raise ImportError(
                    "HOT3D VRS reading needs the official HOT3D toolkit on "
                    "PYTHONPATH or the vendored HandInfra hot3d_utils provider"
                ) from exc
            if package_name not in sys.modules:
                package = types.ModuleType(package_name)
                package.__path__ = [str(provider_dir)]
                package.__package__ = package_name
                sys.modules[package_name] = package
            module = importlib.import_module(
                f"{package_name}.AriaDataProvider"
            )
            AriaDataProvider = module.AriaDataProvider

        self.vrs_path = Path(vrs_path).expanduser().resolve()
        if not self.vrs_path.is_file():
            raise FileNotFoundError(f"HOT3D VRS file not found: {self.vrs_path}")
        self.calibration = str(calibration).lower()
        if self.calibration not in {"online", "factory"}:
            raise ValueError(f"Unsupported calibration mode: {calibration}")
        mps_path = self.vrs_path.parent / "mps"
        self.provider = AriaDataProvider(
            str(self.vrs_path),
            str(mps_path) if self.calibration == "online" else None,
        )

    @staticmethod
    def _stream_id(value: str):
        from projectaria_tools.core.stream_id import StreamId

        return StreamId(str(value))

    def native_calibration(self, timestamp_ns: int, stream_id: str = "214-1"):
        from projectaria_tools.core.calibration import FISHEYE624

        sid = self._stream_id(stream_id)
        if self.calibration == "online":
            return self.provider.get_online_camera_calibration(
                sid,
                timestamp_ns=int(timestamp_ns),
                camera_model=FISHEYE624,
            )
        return self.provider.get_camera_calibration(sid, camera_model=FISHEYE624)

    def pinhole_calibration(
        self,
        timestamp_ns: int,
        stream_id: str = "214-1",
        target_focal: float | None = None,
    ):
        from projectaria_tools.core.calibration import get_linear_camera_calibration

        transform, native = self.native_calibration(timestamp_ns, stream_id)
        width, height = [int(v) for v in native.get_image_size()]
        focal = (
            float(target_focal)
            if target_focal is not None
            else float(native.get_focal_lengths()[0])
        )
        pinhole = get_linear_camera_calibration(width, height, focal)
        return transform, native, pinhole

    def camera_geometry(
        self,
        timestamp_ns: int,
        stream_id: str = "214-1",
        target_focal: float | None = None,
        rotate_cw: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int], float]:
        transform, _native, pinhole = self.pinhole_calibration(
            timestamp_ns,
            stream_id,
            target_focal,
        )
        width, height = [int(v) for v in pinhole.get_image_size()]
        k = calibration_to_k(pinhole)
        if rotate_cw:
            k = rotate_k_cw(k, height)
            output_size = (height, width)
        else:
            output_size = (width, height)
        return se3_to_matrix(transform), k, output_size, float(pinhole.get_focal_lengths()[0])

    def read_rgb(
        self,
        timestamp_ns: int,
        stream_id: str = "214-1",
        target_focal: float | None = None,
        rotate_cw: bool = True,
    ) -> np.ndarray | None:
        from projectaria_tools.core.calibration import distort_by_calibration

        sid = self._stream_id(stream_id)
        image = self.provider.get_image(int(timestamp_ns), sid)
        if image is None:
            return None
        _transform, native, pinhole = self.pinhole_calibration(
            timestamp_ns,
            stream_id,
            target_focal,
        )
        output = distort_by_calibration(image, pinhole, native)
        if output.ndim == 2:
            output = np.repeat(output[..., None], 3, axis=-1)
        if rotate_cw:
            output = np.rot90(output, k=-1)
        return np.ascontiguousarray(output, dtype=np.uint8)


_READER_CACHE: "OrderedDict[tuple[str, str], AriaVrsSequenceReader]" = OrderedDict()
_READER_CACHE_LOCK = Lock()
_READER_CACHE_SIZE = 2


def _get_cached_aria_reader(spec: Hot3DVrsFrameSpec) -> AriaVrsSequenceReader:
    key = (str(spec.vrs_path.expanduser().resolve()), spec.calibration)
    with _READER_CACHE_LOCK:
        reader = _READER_CACHE.pop(key, None)
        if reader is None:
            reader = AriaVrsSequenceReader(key[0], calibration=key[1])
        _READER_CACHE[key] = reader
        while len(_READER_CACHE) > _READER_CACHE_SIZE:
            _READER_CACHE.popitem(last=False)
        return reader


def load_hot3d_vrs_rgb(value: str | Path) -> np.ndarray | None:
    spec = parse_hot3d_vrs_uri(value)
    if spec is None:
        raise ValueError(f"Not a HOT3D VRS URI: {value}")
    if spec.stream_id != "214-1":
        raise NotImplementedError(
            "The streaming reader currently supports Aria RGB stream 214-1 only; "
            f"got {spec.stream_id}."
        )
    reader = _get_cached_aria_reader(spec)
    return reader.read_rgb(
        spec.timestamp_ns,
        spec.stream_id,
        target_focal=spec.focal,
        rotate_cw=spec.rotate_cw,
    )
