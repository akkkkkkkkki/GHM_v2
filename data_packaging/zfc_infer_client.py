#!/usr/bin/env python3
"""Thin client for the deployed 16-frame ZFC inference service.

The API key is intentionally not embedded in this repository. Set
``ZFC_INFER_API_KEY`` before constructing :class:`ZfcInferClient`, or pass an
explicit ``api_key`` from a caller-owned secret store.
"""

from __future__ import annotations

import io
import os
import sys
import time
from typing import Any

import httpx
import numpy as np


DEFAULT_SERVER_URL = (
    "https://p5pedqdmcgqdcb5ghhaabhckgbmckhqa.openapi-qb-nat2.sii.edu.cn"
)


def _as_text(value: Any) -> str:
    """Decode scalar/string values from an NPZ without producing ``b'...'``."""
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


class ZfcInferClient:
    """Small synchronous client for one 16-frame ZFC request at a time."""

    N_FRAMES = 16
    PROTOCOL_VERSION = 1

    def __init__(
        self,
        server_url: str = DEFAULT_SERVER_URL,
        api_key: str | None = None,
        timeout: float = 1800.0,
        retries: int = 2,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.api_key = os.environ.get("ZFC_INFER_API_KEY") or api_key
        if not self.api_key:
            raise ValueError(
                "ZFC API key is missing; export ZFC_INFER_API_KEY before running"
            )
        self.timeout = float(timeout)
        self.retries = int(retries)
        if self.timeout <= 0:
            raise ValueError(f"timeout must be positive, got {self.timeout}")
        if self.retries < 0:
            raise ValueError(f"retries must be non-negative, got {self.retries}")

    def _validate(self, video: np.ndarray, intri: Any) -> tuple[np.ndarray, np.ndarray]:
        """Validate caller-owned inputs before any network request."""
        video = np.ascontiguousarray(video, dtype=np.float32)
        if (
            video.ndim != 4
            or video.shape[0] != self.N_FRAMES
            or video.shape[3] != 3
        ):
            raise ValueError(
                f"video must be [{self.N_FRAMES}, H, W, 3], got {video.shape}"
            )
        height, width = video.shape[1], video.shape[2]
        if not (256 <= height <= 512 and 256 <= width <= 512):
            raise ValueError(f"H,W must be within [256, 512], got {height}x{width}")
        if not np.isfinite(video).all():
            raise ValueError("video must contain only finite values")
        if video.min() < 0.0 or video.max() > 1.0:
            raise ValueError("video values must lie in [0, 1]")

        intri_array = np.asarray(intri, dtype=np.float64).reshape(-1)
        if intri_array.shape != (4,):
            raise ValueError(
                f"intri must be [fx, fy, cx, cy], got shape {intri_array.shape}"
            )
        if not np.isfinite(intri_array).all():
            raise ValueError("intri must contain only finite values")
        if intri_array[0] <= 0 or intri_array[1] <= 0:
            raise ValueError(
                "intri must be [fx, fy, cx, cy] with fx/fy > 0, "
                f"got {intri_array.tolist()}"
            )
        return video, intri_array

    def _pack_headers(self, intri: np.ndarray, shape: tuple[int, ...]) -> dict[str, str]:
        # Content-Type is part of the deployed protocol even though the body is
        # raw contiguous float32 bytes rather than textual JSON.
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "X-Video-Shape": ",".join(str(dim) for dim in shape),
            "X-Video-Dtype": "float32",
            "X-Intri": ",".join(repr(float(value)) for value in intri),
        }

    def _unpack_response(self, content: bytes) -> dict[str, Any]:
        with np.load(io.BytesIO(content), allow_pickle=False) as packed:
            protocol_version = int(np.asarray(packed["protocol_version"]).item())
            if protocol_version != self.PROTOCOL_VERSION:
                raise ValueError(
                    f"protocol version {protocol_version} != client "
                    f"{self.PROTOCOL_VERSION}; update the client"
                )
            side_order = [_as_text(side) for side in packed["hand_side_order"].tolist()]
            if sorted(side_order) != ["left", "right"]:
                raise ValueError(f"unexpected hand_side_order: {side_order}")

            def hand(side: str) -> dict[str, np.ndarray]:
                index = side_order.index(side)
                return {
                    "valid": np.asarray(packed["hand_valid"][:, index]).copy(),
                    "detected": np.asarray(
                        packed["hand_detected"][:, index]
                    ).copy(),
                    "empty_token": np.asarray(
                        packed["hand_empty_token"][:, index]
                    ).copy(),
                    "global_rot_matrix": np.asarray(
                        packed["hand_global_rotation_matrix"][:, index]
                    ).copy(),
                    "theta_matrix": np.asarray(
                        packed["hand_theta_matrix"][:, index]
                    ).copy(),
                    "beta": np.asarray(packed["hand_beta"][:, index]).copy(),
                    "t_hand": np.asarray(
                        packed["hand_translation_camera"][:, index]
                    ).copy(),
                    "observation_count": np.asarray(
                        packed["hand_observation_count"][:, index]
                    ).copy(),
                }

            boxes = np.asarray(packed["boxes_xyxy_score"]).copy()
            result: dict[str, Any] = {
                "left_hand": hand("left"),
                "right_hand": hand("right"),
                "camera_extrinsics": np.asarray(
                    packed["T_cam_from_world"]
                ).copy(),
                "camera_extrinsics_inv": np.asarray(
                    packed["T_world_from_cam"]
                ).copy(),
                "bboxes": {
                    side: boxes[:, side_order.index(side)].copy()
                    for side in ("left", "right")
                },
                "intrinsics_native": np.asarray(
                    packed["intrinsics_native"]
                ).copy(),
                "fps": float(np.asarray(packed["source_fps"]).item()),
                "camera_convention": _as_text(packed["camera_convention"]),
            }
        return result

    def infer(self, video: np.ndarray, intri: Any) -> dict[str, Any] | None:
        """Return per-frame MANO/camera/bbox output, or ``None`` on service failure.

        Invalid caller inputs still raise ``ValueError``. HTTP, connection, and
        malformed-response failures are printed, retried, and finally return
        ``None`` so a batch annotation job can continue with later windows.
        """
        video, intri_array = self._validate(video, intri)
        headers = self._pack_headers(intri_array, video.shape)
        payload = video.tobytes()
        timeout_policy = httpx.Timeout(self.timeout, connect=10.0)

        with httpx.Client(timeout=timeout_policy) as session:
            for attempt in range(self.retries + 1):
                try:
                    response = session.post(
                        self.server_url + "/infer",
                        content=payload,
                        headers=headers,
                    )
                    if response.status_code != 200:
                        print(
                            f"[zfc-client] HTTP {response.status_code}: "
                            f"{response.text[:200]}",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        try:
                            return self._unpack_response(response.content)
                        except Exception as error:
                            print(
                                f"[zfc-client] response unusable: {error}",
                                file=sys.stderr,
                                flush=True,
                            )
                except httpx.HTTPError as error:
                    print(
                        f"[zfc-client] request failed: {error}",
                        file=sys.stderr,
                        flush=True,
                    )
                if attempt < self.retries:
                    time.sleep(2.0 ** (attempt + 1))
        return None


if __name__ == "__main__":
    print(
        "This module is a client library. Use annotate_egodex_zfc.py for EgoDex.",
        file=sys.stderr,
    )
