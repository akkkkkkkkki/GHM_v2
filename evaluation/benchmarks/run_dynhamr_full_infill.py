#!/usr/bin/env python3
"""Run released Dyn-HaMR refinement stages on the fair HOT3D infill gaps.

The standalone HMP result is used as the right-hand Stage-I initialization.
The released root fit, smooth fit, camera/world representation and HMP prior
fit are then run on a 128-frame window. Observed-only terms are explicitly
masked; temporal, biological and penetration regularizers span the gap.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
DEFAULT_DYNHAMR_ROOT = WORKSPACE / "Dyn-HaMR"
DEFAULT_MANIFEST = WORKSPACE / (
    "outputs/hot3d_fair_infill/protocols/"
    "hot3d_test_right_shared_yolo_offimage_v3.json"
)
DEFAULT_INPUT = WORKSPACE / (
    "outputs/hot3d_fair_infill/dynhamr_full_shared_yolo_v1/inputs"
)
DEFAULT_HMP = WORKSPACE / (
    "outputs/hot3d_fair_infill/dynhamr_hmp_shared_yolo_v1/predictions"
)
DEFAULT_OUTPUT = WORKSPACE / (
    "outputs/hot3d_fair_infill/dynhamr_full_shared_yolo_v1/predictions"
)
DEFAULT_WORK = WORKSPACE / (
    "outputs/hot3d_fair_infill/dynhamr_full_shared_yolo_v1/work"
)
CLIP_LENGTH = 128
TIP_JOINTS = (4, 8, 12, 16, 20)
TIP_VERTS = (744, 320, 443, 554, 671)
SCHEMA = "dynhamr_full_hot3d_prediction_v1"
SCRIPT_PATH = Path(__file__).resolve()
SMOOTH_LR_FALLBACK_FACTORS = (1.0, 0.3, 0.1, 0.03)
PAIRWISE_DISTANCE_EPSILON_SQ = 1e-12


class NonfiniteOptimizerStep(RuntimeError):
    pass


def stable_pcl_pcl_pairwise_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    use_cuda: bool = True,
    squared: bool = False,
) -> torch.Tensor:
    """Dyn-HaMR pairwise distance with a finite derivative at zero.

    The released contact loss applies ``sqrt(distance_sq)`` and immediately
    squares the selected distance again. Its clamp permits an exact zero,
    where the square-root backward pass can yield NaN even though the loss is
    finite. A one-micron distance floor preserves all material loss values and
    keeps that derivative finite.
    """
    del use_cuda
    xx = torch.bmm(x, x.transpose(2, 1))
    yy = torch.bmm(y, y.transpose(2, 1))
    xy = torch.bmm(x, y.transpose(2, 1))
    x_norm = torch.diagonal(xx, dim1=1, dim2=2).unsqueeze(2)
    y_norm = torch.diagonal(yy, dim1=1, dim2=2).unsqueeze(1)
    distance_sq = torch.clamp(x_norm + y_norm - 2 * xy, min=0.0)
    if squared:
        return distance_sq
    return torch.sqrt(
        torch.clamp(distance_sq, min=PAIRWISE_DISTANCE_EPSILON_SQ)
    )


def install_stable_penetration_distance(losses_module: Any) -> None:
    losses_module.pcl_pcl_pairwise_distance = stable_pcl_pcl_pairwise_distance


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def atomic_npz(path: Path, **values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **values)
    tmp.replace(path)


def selected_rows(manifest: dict[str, Any], seqs: list[str] | None, limit: int | None):
    rows = list(manifest["sequences"])
    if seqs:
        wanted = {str(value).removeprefix("seq_") for value in seqs}
        rows = [row for row in rows if str(row["seq"]) in wanted]
        found = {str(row["seq"]) for row in rows}
        if wanted - found:
            raise KeyError(f"Unknown sequence ids: {sorted(wanted - found)}")
    if limit is not None:
        rows = rows[:limit]
    rows = [
        row for row in rows
        if any(segment["context"] == "two_sided" for segment in row["segments"])
    ]
    if not rows:
        raise ValueError("No selected sequence has a two-sided gap")
    return rows


def window_start(length: int, left: int, right: int) -> int:
    if not (0 <= left < right < length):
        raise ValueError(f"Invalid anchors left={left}, right={right}, length={length}")
    if right - left + 1 > CLIP_LENGTH:
        raise ValueError(f"Anchor span {right-left+1} exceeds {CLIP_LENGTH}")
    if length <= CLIP_LENGTH:
        return 0
    lower = max(0, right - CLIP_LENGTH + 1)
    upper = min(left, length - CLIP_LENGTH)
    preferred = (left + right - CLIP_LENGTH + 1) // 2
    return min(max(preferred, lower), upper)


def sequence_seed(seed: int, seq: str, segment_index: int) -> int:
    value = hashlib.sha256(f"{seed}:{seq}:{segment_index}".encode()).digest()
    return int.from_bytes(value[:4], "little")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def interpolate_track(
    local_rotmat: np.ndarray,
    transl: np.ndarray,
    betas: np.ndarray,
    joints2d: np.ndarray,
    observed: np.ndarray,
    start: int,
    real_length: int,
) -> dict[str, np.ndarray]:
    end = min(start + CLIP_LENGTH, real_length)
    known_global = np.flatnonzero(observed[start:end]) + start
    if known_global.size < 1:
        raise ValueError("A selected track has no observation in its window")
    known = known_global - start
    times = np.arange(CLIP_LENGTH)
    query = np.clip(times, known[0], known[-1])

    rotations = np.empty((CLIP_LENGTH, 16, 3, 3), dtype=np.float32)
    if known.size == 1:
        rotations[:] = local_rotmat[known_global[0]]
    else:
        for joint in range(16):
            rotations[:, joint] = Slerp(
                known, Rotation.from_matrix(local_rotmat[known_global, joint])
            )(query).as_matrix().astype(np.float32)

    def interp_vectors(values: np.ndarray) -> np.ndarray:
        flat = values[known_global].reshape(known.size, -1)
        out = np.empty((CLIP_LENGTH, flat.shape[1]), dtype=np.float32)
        if known.size == 1:
            out[:] = flat[0]
        else:
            for column in range(flat.shape[1]):
                out[:, column] = np.interp(times, known, flat[:, column])
        return out.reshape(CLIP_LENGTH, *values.shape[1:])

    translation = interp_vectors(transl)
    shape = interp_vectors(betas)
    points2d = interp_vectors(joints2d[..., :2])
    confidence = np.zeros((CLIP_LENGTH, 21, 1), dtype=np.float32)
    confidence[known] = 1.0
    points2d = np.concatenate([points2d, confidence], axis=-1)

    vis_mask = np.full(CLIP_LENGTH, -1.0, dtype=np.float32)
    vis_mask[known[0]:known[-1] + 1] = 0.0
    vis_mask[known] = 1.0
    rotations[known] = local_rotmat[known_global]
    translation[known] = transl[known_global]
    shape[known] = betas[known_global]
    points2d[known] = joints2d[known_global]
    if end - start < CLIP_LENGTH:
        vis_mask[end - start:] = -1.0
        points2d[end - start:, :, 2] = 0.0
    return {
        "local_rotmat": rotations,
        "transl": translation,
        "betas": shape,
        "joints2d": points2d,
        "vis_mask": vis_mask,
        "observed_mask": vis_mask > 0,
    }


def apply_hmp_initialization(
    track: dict[str, np.ndarray],
    hmp: dict[str, np.ndarray],
    segment: dict[str, Any],
    window_start_index: int,
    side: int,
) -> None:
    target = np.arange(int(segment["start"]), int(segment["end_exclusive"]))
    local = target - window_start_index
    valid_values = hmp["hmp_valid"]
    valid = (
        valid_values[target, side]
        if valid_values.ndim == 2
        else valid_values[target]
    ).astype(bool)
    if not valid.all():
        raise RuntimeError(f"Standalone HMP is missing target frames {target[~valid].tolist()}")
    global_orient = hmp["hmp_global_orient"]
    hand_pose = hmp["hmp_hand_pose"]
    betas = hmp["hmp_betas"]
    transl = hmp["hmp_transl_c"]
    if global_orient.ndim == 3:
        global_orient = global_orient[:, side]
        hand_pose = hand_pose[:, side]
        betas = betas[:, side]
        transl = transl[:, side]
    axis = np.concatenate(
        [
            global_orient[target, None],
            hand_pose[target].reshape(-1, 15, 3),
        ],
        axis=1,
    )
    track["local_rotmat"][local] = Rotation.from_rotvec(
        axis.reshape(-1, 3)
    ).as_matrix().reshape(-1, 16, 3, 3).astype(np.float32)
    hmp_translation = transl[target].copy()
    if side == 0:
        # Dyn-HaMR represents left tracks by mirroring a right MANO model.
        hmp_translation[:, 0] *= -1.0
    track["transl"][local] = hmp_translation
    track["betas"][local] = betas[target]


class CameraWindow:
    def __init__(self, T_w2c: np.ndarray, K: np.ndarray):
        self.cam_R = torch.from_numpy(T_w2c[:, :3, :3]).float()
        self.cam_t = torch.from_numpy(T_w2c[:, :3, 3]).float()
        self.intrins = torch.from_numpy(
            np.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], axis=-1)
        ).float()
        self.is_static = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "cam_R": self.cam_R,
            "cam_t": self.cam_t,
            "intrins": self.intrins,
            "static": self.is_static,
        }

    def cam2world(self):
        rotation = self.cam_R.transpose(-1, -2)
        translation = -torch.einsum("bij,bj->bi", rotation, self.cam_t)
        return rotation, translation


class WindowDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        seq_name: str,
        tracks: dict[int, dict[str, np.ndarray]],
        T_w2c: np.ndarray,
        K: np.ndarray,
        image_shape: np.ndarray,
    ):
        self.seq_name = seq_name
        self.track_ids = [str(side) for side in sorted(tracks)]
        self.track_vis_masks = [tracks[int(side)]["observed_mask"] for side in self.track_ids]
        self.start_idx = 0
        self.end_idx = CLIP_LENGTH
        self.data_start = 0
        self.data_end = CLIP_LENGTH
        self.seq_len = CLIP_LENGTH
        self.img_size = (int(image_shape[1]), int(image_shape[0]))
        self.sel_img_paths: list[str] = []
        self.cam_data = CameraWindow(T_w2c, K)
        self.data_dict = {
            "init_body_pose": [],
            "init_body_shape": [],
            "init_root_orient": [],
            "init_trans": [],
        }
        self.items: list[dict[str, Any]] = []
        for side in sorted(tracks):
            track = tracks[side]
            aa = Rotation.from_matrix(track["local_rotmat"].reshape(-1, 3, 3)).as_rotvec()
            aa = aa.reshape(CLIP_LENGTH, 16, 3).astype(np.float32)
            self.data_dict["init_body_pose"].append(aa[:, 1:])
            self.data_dict["init_body_shape"].append(track["betas"])
            self.data_dict["init_root_orient"].append(aa[:, 0])
            self.data_dict["init_trans"].append(track["transl"])
            visible = np.flatnonzero(track["observed_mask"])
            self.items.append(
                {
                    "joints2d": torch.from_numpy(track["joints2d"]).float(),
                    "init_body_pose": torch.from_numpy(aa[:, 1:]).float(),
                    "init_body_shape": torch.from_numpy(track["betas"]).float(),
                    "init_root_orient": torch.from_numpy(aa[:, 0]).float(),
                    "init_trans": torch.from_numpy(track["transl"]).float(),
                    "is_right": torch.full((CLIP_LENGTH,), float(side)),
                    "vis_mask": torch.from_numpy(track["vis_mask"]).float(),
                    "observed_mask": torch.from_numpy(track["observed_mask"]).bool(),
                    "seq_interval": torch.tensor([0, CLIP_LENGTH], dtype=torch.int32),
                    "track_interval": torch.tensor(
                        [int(visible[0]), int(visible[-1]) + 1], dtype=torch.int32
                    ),
                    "track_id": side,
                    "seq_name": seq_name,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]

    def load_data(self, interp_input: bool = True) -> None:
        del interp_input

    def get_camera_data(self) -> dict[str, Any]:
        return self.cam_data.as_dict()


def pad_window(value: np.ndarray, start: int, length: int) -> np.ndarray:
    selected = value[start:min(start + CLIP_LENGTH, length)]
    if selected.shape[0] < CLIP_LENGTH:
        selected = np.concatenate(
            [selected, np.repeat(selected[-1:], CLIP_LENGTH - selected.shape[0], axis=0)],
            axis=0,
        )
    return selected


def load_config(args: argparse.Namespace, seq_name: str, work_dir: Path):
    from omegaconf import OmegaConf

    code = args.dynhamr_root / "dyn-hamr"
    cfg = OmegaConf.load(code / "confs/config.yaml")
    cfg.optim = OmegaConf.load(args.optim_config)["optim"]
    cfg.paths.base_dir = str(args.dynhamr_root)
    cfg.paths.DATA_DIR = str(args.dynhamr_root / "_DATA/data")
    cfg.paths.vposer = str(args.dynhamr_root / "VPoser/pretrained/Vposer_right_mirrored")
    cfg.MANO.MODEL_PATH = str(args.dynhamr_root / "_DATA/data/mano")
    cfg.HMP.config = args.hmp_config.name
    cfg.HMP.vid_path = str(work_dir / "frames")
    cfg.HMP.exp_name = seq_name
    cfg.data = OmegaConf.create({"seq": seq_name})
    cfg.model.use_init = True
    cfg.model.opt_cams = False
    cfg.model.opt_scale = True
    cfg.run_prior = True
    cfg.run_vis = False
    cfg.fps = 30
    cfg.optim.root.num_iters = args.root_iters
    cfg.optim.smooth.num_iters = args.smooth_iters
    return cfg


def add_dynhamr_paths(dynhamr_root: Path) -> Path:
    code = dynhamr_root / "dyn-hamr"
    for path in (code / "HMP", code / "src/human_body_prior", code):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return code


def optimizer_checkpoint_group(path: Path) -> dict[str, Any] | None:
    """Read the saved torch.optim parameter group without loading it on CUDA."""
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    groups = payload.get("optim", {}).get("param_groups", [])
    if not groups:
        return None
    return groups[0]


def model_parameters_are_finite(model: Any) -> bool:
    return all(
        not torch.is_tensor(value) or bool(torch.isfinite(value).all())
        for value in model.params.get_dict().values()
    )


def checkpoint_parameters_are_finite(path: Path) -> bool:
    if not path.is_file():
        return True
    values = torch.load(path, map_location="cpu", weights_only=False)
    return all(
        not torch.is_tensor(value) or bool(torch.isfinite(value).all())
        for value in values.values()
    )


def install_nonfinite_step_guard(optimizer: Any) -> None:
    """Restore the last in-memory finite state if an update corrupts params."""
    original_optim_step = optimizer.optim_step

    def guarded_optim_step(
        stage: Any, obs_data: dict[str, Any], step: int, writer: Any = None
    ) -> Any:
        parameter_snapshot = {
            name: getattr(stage.model.params, name).detach().clone()
            for name in stage.model.params.param_names
        }
        optimizer_snapshot = copy.deepcopy(stage.optim.state_dict())

        def restore() -> None:
            with torch.no_grad():
                for name, value in parameter_snapshot.items():
                    target = getattr(stage.model.params, name)
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
            stage.optim.load_state_dict(optimizer_snapshot)
            stage.cur_loss = float("nan")

        try:
            result = original_optim_step(obs_data, step, writer)
        except Exception as error:
            if not model_parameters_are_finite(stage.model):
                restore()
                raise NonfiniteOptimizerStep(
                    f"{stage.name}: step {step} raised after corrupting parameters"
                ) from error
            raise
        if not model_parameters_are_finite(stage.model):
            restore()
            raise NonfiniteOptimizerStep(
                f"{stage.name}: step {step} produced non-finite parameters"
            )
        return result

    optimizer.optim_step = types.MethodType(guarded_optim_step, optimizer)


def apply_optimizer_group_overrides(
    optimizer: Any, overrides: dict[str, Any]
) -> None:
    for group in optimizer.optim.param_groups:
        group.update(overrides)


def install_in_place_checkpoint_loader(
    optimizer: Any,
    log: Any = print,
    param_group_overrides: dict[str, Any] | None = None,
) -> None:
    """Keep optimizer parameter references valid while restoring a checkpoint.

    Dyn-HaMR's Params.load_dict replaces every ``nn.Parameter``. That leaves an
    already-created optimizer pointing at the old tensors and also clears
    ``requires_grad``. Restore values in place instead.
    """

    def load_checkpoint(stage: Any, out_dir: str, device: Any = None) -> None:
        if device is None:
            device = torch.device("cpu")
        stage_dir = Path(out_dir)
        param_path = stage_dir / f"{stage.name}_params.pth"
        if param_path.is_file():
            values = torch.load(
                param_path, map_location=device, weights_only=False
            )
            with torch.no_grad():
                for name, value in values.items():
                    target = getattr(stage.model.params, name)
                    if target.shape != value.shape:
                        raise ValueError(
                            f"{stage.name}: checkpoint shape mismatch for {name}: "
                            f"{tuple(value.shape)} != {tuple(target.shape)}"
                        )
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
            log(f"Params loaded in place from {param_path}")

        optim_path = stage_dir / f"{stage.name}_optim.pth"
        if optim_path.is_file():
            payload = torch.load(
                optim_path, map_location=device, weights_only=False
            )
            stage.optim.load_state_dict(payload["optim"])
            apply_optimizer_group_overrides(
                stage, param_group_overrides or {}
            )
            stage.cur_step = int(payload["cur_step"])
            log(f"Optimizer loaded from {optim_path} at iter {stage.cur_step}")

    optimizer.load_checkpoint = types.MethodType(load_checkpoint, optimizer)


def run_optimizer_with_lr_fallbacks(
    optimizer_cls: Any,
    model: Any,
    stage_weights: list[dict[str, float]],
    obs_data: dict[str, Any],
    num_iters: int,
    out_dir: Path,
    opts: dict[str, Any],
    learning_rates: list[float],
    log: Any = print,
    param_group_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recover a released L-BFGS stage from non-finite line-search steps.

    The released optimizer saves parameters before every outer step and rolls
    back to that finite checkpoint when its loss becomes NaN, but then exits.
    Retain the restored parameters, discard only the unstable L-BFGS history,
    and retry with a smaller initial step size.
    """
    stage_name = str(optimizer_cls.name)
    param_path = out_dir / f"{stage_name}_params.pth"
    optim_path = out_dir / f"{stage_name}_optim.pth"
    attempts: list[dict[str, Any]] = []
    for attempt_index, learning_rate in enumerate(learning_rates):
        if not checkpoint_parameters_are_finite(param_path):
            log(f"{stage_name}: discarding a non-finite parameter checkpoint")
            param_path.unlink()
            if optim_path.is_file():
                optim_path.unlink()
        desired_group = {"lr": learning_rate, **(param_group_overrides or {})}
        cached_group = optimizer_checkpoint_group(optim_path)
        group_mismatch = cached_group is not None and any(
            (
                not math.isclose(
                    float(cached_group[key]), float(value),
                    rel_tol=1e-9, abs_tol=1e-12,
                )
                if isinstance(value, (float, int)) and not isinstance(value, bool)
                else cached_group.get(key) != value
            )
            for key, value in desired_group.items()
        )
        if group_mismatch:
            optim_path.unlink()
        attempt_opts = dict(opts)
        attempt_opts["lr"] = learning_rate
        optimizer = optimizer_cls(model, stage_weights, **attempt_opts)
        apply_optimizer_group_overrides(optimizer, desired_group)
        install_in_place_checkpoint_loader(optimizer, log, desired_group)
        if hasattr(optimizer, "optim_step"):
            install_nonfinite_step_guard(optimizer)
        try:
            optimizer.run(obs_data, num_iters, str(out_dir), None, None)
        except (ValueError, NonfiniteOptimizerStep):
            loss = float(optimizer.cur_loss)
            if math.isfinite(loss):
                raise
            if not model_parameters_are_finite(model):
                raise RuntimeError(
                    f"{stage_name}: NaN rollback did not restore finite parameters"
                )
            attempts.append(
                {
                    "lr": learning_rate,
                    "param_group_overrides": param_group_overrides or {},
                    "status": "nonfinite_loss_rolled_back",
                    "outer_step": int(optimizer.cur_step),
                }
            )
            if optim_path.is_file():
                optim_path.unlink()
            if attempt_index + 1 == len(learning_rates):
                raise RuntimeError(
                    f"{stage_name}: non-finite loss at every fallback learning rate"
                )
            next_lr = learning_rates[attempt_index + 1]
            log(
                f"{stage_name}: non-finite L-BFGS step at lr={learning_rate}; "
                f"restored finite parameters and retrying with lr={next_lr}"
            )
            continue
        attempts.append(
            {
                "lr": learning_rate,
                "param_group_overrides": param_group_overrides or {},
                "status": "complete",
                "outer_step": int(optimizer.cur_step),
            }
        )
        return {"stage": stage_name, "attempts": attempts}
    raise AssertionError("unreachable optimizer fallback state")


def run_released_stages(cfg: Any, dataset: WindowDataset, out_dir: Path, device: torch.device):
    from body_model import MANO
    from optim import losses as dynhamr_losses
    from optim.base_scene import BaseSceneModel
    from optim.optimizers import RootOptimizer, SmoothOptimizer
    from util.logger import Logger
    from util.tensor import move_to
    from torch.utils.data import DataLoader
    from HMP.fitting import run_prior

    install_stable_penetration_distance(dynhamr_losses)

    out_dir.mkdir(parents=True, exist_ok=True)
    Logger.init(str(out_dir / "opt_log.txt"))
    batch_size = len(dataset)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    obs_data = move_to(next(iter(loader)), device)
    cam_data = move_to(dataset.get_camera_data(), device)
    stage_weights = [
        {key: values[index] for key, values in cfg.optim.loss_weights.items()}
        for index in range(3)
    ]
    mano_cfg = {key.lower(): value for key, value in dict(cfg.MANO).items()}
    hand_model = MANO(
        batch_size=batch_size * CLIP_LENGTH, pose2rot=True, **mano_cfg
    ).to(device)
    model = BaseSceneModel(
        batch_size, CLIP_LENGTH, hand_model, None, **cfg.model
    )
    model.initialize(obs_data, cam_data)
    model.to(device)
    opts = dict(cfg.optim.options)
    root_lr = float(cfg.optim.root.get("lr", opts["lr"]))
    root_lrs = [root_lr * factor for factor in SMOOTH_LR_FALLBACK_FACTORS]
    root_audit = run_optimizer_with_lr_fallbacks(
        RootOptimizer,
        model,
        stage_weights,
        obs_data,
        int(cfg.optim.root.num_iters),
        out_dir,
        opts,
        root_lrs,
        Logger.log,
    )
    smooth_lr = float(cfg.optim.smooth.get("lr", opts["lr"]))
    smooth_lrs = [
        smooth_lr * factor for factor in SMOOTH_LR_FALLBACK_FACTORS
    ]
    smooth_inner_iters = int(cfg.optim.smooth.get("lbfgs_max_iter", 1))
    smooth_line_search = cfg.optim.smooth.get("line_search_fn", None)
    smooth_group_overrides = {
        "max_iter": smooth_inner_iters,
        "max_eval": max(1, smooth_inner_iters * 5 // 4),
        "line_search_fn": smooth_line_search,
    }
    smooth_audit = run_optimizer_with_lr_fallbacks(
        SmoothOptimizer,
        model,
        stage_weights,
        obs_data,
        int(cfg.optim.smooth.num_iters),
        out_dir,
        opts,
        smooth_lrs,
        Logger.log,
        smooth_group_overrides,
    )
    prior_dir = out_dir / "prior"
    run_prior(
        cfg, dataset, str(out_dir), device, ["smooth_fit"], obs_data,
        hand_model, cfg, cfg.data, str(prior_dir),
    )
    prior_paths = sorted(prior_dir.glob("*_world_results.npz"))
    if len(prior_paths) != 1:
        raise RuntimeError(f"Expected one prior result, found {prior_paths}")
    return hand_model, prior_paths[0], {
        "root": root_audit,
        "smooth": smooth_audit,
    }


def canonical_points(joints: torch.Tensor, verts: torch.Tensor) -> torch.Tensor:
    result = joints.clone()
    result[..., list(TIP_JOINTS), :] = verts[..., list(TIP_VERTS), :]
    return result


def prior_joints_c0(
    hand_model: Any,
    prior_path: Path,
    sequence_T_w2c: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray]:
    from body_model.utils import run_mano

    with np.load(prior_path) as values:
        root = torch.from_numpy(values["root_orient"]).float().to(device)
        trans = torch.from_numpy(values["trans"]).float().to(device)
        pose = torch.from_numpy(values["pose_body"]).float().to(device).reshape(root.shape[0], CLIP_LENGTH, 45)
        betas = torch.from_numpy(values["betas"]).float().to(device)
        is_right = torch.from_numpy(values["is_right"]).float().to(device)
        scale = float(np.asarray(values["world_scale"]).reshape(-1)[0]) if "world_scale" in values else 1.0
    if betas.ndim == 3:
        betas = betas.mean(dim=1)
    with torch.no_grad():
        geometry = run_mano(hand_model, trans, root, pose, is_right, betas)
    points_w = canonical_points(geometry["joints"], geometry["vertices"])
    T0 = torch.from_numpy(sequence_T_w2c[0]).float().to(device)
    rotation = T0[:3, :3]
    translation = T0[:3, 3] * scale
    points_c0 = torch.einsum("ij,btpj->btpi", rotation, points_w) + translation
    sides = is_right[:, 0].round().long().detach().cpu().numpy()
    return points_c0.detach().cpu(), sides


def observed_frontend_c0(row: dict[str, Any], T_w2c: np.ndarray) -> torch.Tensor:
    frontend = torch.load(Path(row["frontend"]), map_location="cpu", weights_only=False)
    length = len(T_w2c)
    joints = torch.as_tensor(
        frontend["prediction"]["pred_geom_c"]["joints"]
    ).float()[:length]
    verts = torch.as_tensor(
        frontend["prediction"]["pred_geom_c"]["verts"]
    ).float()[:length]
    points = canonical_points(joints, verts)
    cameras = torch.from_numpy(T_w2c).float()
    relative = cameras[:1] @ torch.linalg.inv(cameras)
    result = torch.einsum("tij,thpj->thpi", relative[:, :3, :3], points)
    result += relative[:, :3, 3][:, None, None]
    return result


def source_identity(args: argparse.Namespace, row: dict[str, Any]) -> dict[str, Any]:
    from omegaconf import OmegaConf

    input_path = args.input_dir / f"seq_{row['seq']}.npz"
    hmp_path = args.hmp_dir / f"seq_{row['seq']}.npz"
    code = args.dynhamr_root / "dyn-hamr"
    optim = OmegaConf.load(args.optim_config)["optim"]
    smooth_lr = float(optim.smooth.get("lr", optim.options.lr))
    smooth_inner_iters = int(optim.smooth.get("lbfgs_max_iter", 1))
    smooth_line_search = optim.smooth.get("line_search_fn", None)
    return {
        "schema": SCHEMA,
        "seq": str(row["seq"]),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "input": file_identity(input_path),
        "stage1_hmp": file_identity(hmp_path),
        "adapter_sha256": sha256(SCRIPT_PATH),
        "optim_config": {**file_identity(args.optim_config), "sha256": sha256(args.optim_config)},
        "hmp_config": {**file_identity(args.hmp_config), "sha256": sha256(args.hmp_config)},
        "mask_patch_sha256": sha256(code / "HMP/fitting.py"),
        "loss_patch_sha256": sha256(code / "optim/losses.py"),
        "root_iters": args.root_iters,
        "smooth_iters": args.smooth_iters,
        "prior_stage_iters": [400, 400],
        "smooth_lr": smooth_lr,
        "smooth_lbfgs_max_iter": smooth_inner_iters,
        "smooth_line_search_fn": smooth_line_search,
        "smooth_lr_fallback_factors": list(SMOOTH_LR_FALLBACK_FACTORS),
        "penetration_distance_epsilon_sq": PAIRWISE_DISTANCE_EPSILON_SQ,
        "clip_length": CLIP_LENGTH,
        "seed": args.seed,
        "prediction_scope": "two_sided",
        "camera_source": (
            f"{str(row.get('dataset', 'hot3d')).upper()} T_w2c_raw "
            "(metric trajectory)"
        ),
        "camera_pose_optimization": False,
        "world_scale_optimization": True,
        "observed_objective_mask": True,
        "bmc_enabled": True,
        "penetration_enabled_when_two_hands": True,
    }


def run_row(row: dict[str, Any], args: argparse.Namespace, device: torch.device) -> None:
    seq = str(row["seq"])
    input_path = args.input_dir / f"seq_{seq}.npz"
    hmp_path = args.hmp_dir / f"seq_{seq}.npz"
    output_path = args.output_dir / f"seq_{seq}.npz"
    audit_path = args.output_dir / f"seq_{seq}.json"
    identity = source_identity(args, row)
    if not args.force and output_path.is_file() and audit_path.is_file():
        try:
            if read_json(audit_path).get("identity") == identity:
                print(f"[dynhamr-full] seq_{seq}: current", flush=True)
                return
        except (OSError, json.JSONDecodeError):
            pass

    with np.load(input_path) as values:
        local_rotmat = values["local_rotmat"].astype(np.float32)
        transl = values["transl_c"].astype(np.float32)
        betas = values["betas"].astype(np.float32)
        joints2d = values["joints2d"].astype(np.float32)
        observed = values["observed"].astype(bool)
        target = values["target"].astype(bool)
        K = values["K_fullimg"].astype(np.float32)
        T_w2c = values["T_w2c_raw"].astype(np.float32)
        image_shape = values["image_shape"].astype(np.int64)
    with np.load(hmp_path) as values:
        hmp = {key: values[key].copy() for key in values.files}
    length = int(row["length"])
    expected_shapes = {
        "local_rotmat": (length, 2, 16, 3, 3),
        "transl": (length, 2, 3),
        "betas": (length, 2, 10),
        "joints2d": (length, 2, 21, 3),
        "observed": (length, 2),
        "target": (length, 2),
        "K": (length, 3, 3),
        "T_w2c": (length, 4, 4),
    }
    actual_shapes = {
        "local_rotmat": local_rotmat.shape,
        "transl": transl.shape,
        "betas": betas.shape,
        "joints2d": joints2d.shape,
        "observed": observed.shape,
        "target": target.shape,
        "K": K.shape,
        "T_w2c": T_w2c.shape,
    }
    if actual_shapes != expected_shapes:
        raise ValueError(f"seq_{seq}: bad full input shapes {actual_shapes}")
    if np.any(observed & target):
        raise RuntimeError(f"seq_{seq}: target leakage in prepared observations")

    prediction = torch.full((length, 2, 21, 3), float("nan"))
    valid = torch.zeros(length, 2, dtype=torch.bool)
    observed_c0 = observed_frontend_c0(row, T_w2c)
    prediction[torch.from_numpy(observed)] = observed_c0[torch.from_numpy(observed)]
    valid[torch.from_numpy(observed)] = True
    segment_audits: list[dict[str, Any]] = []
    for segment_index, segment in enumerate(row["segments"]):
        if segment["context"] != "two_sided":
            continue
        target_side = int(segment["side_index"])
        start = window_start(
            length, int(segment["left_observation"]), int(segment["right_observation"])
        )
        tracks: dict[int, dict[str, np.ndarray]] = {}
        for side in (0, 1):
            if observed[start:min(start + CLIP_LENGTH, length), side].sum() < 1:
                continue
            tracks[side] = interpolate_track(
                local_rotmat[:, side], transl[:, side], betas[:, side],
                joints2d[:, side], observed[:, side], start, length,
            )
        if target_side not in tracks:
            raise RuntimeError(
                f"seq_{seq}: selected window has no {( 'left', 'right')[target_side]} track"
            )
        apply_hmp_initialization(
            tracks[target_side], hmp, segment, start, target_side
        )
        T_window = pad_window(T_w2c, start, length)
        K_window = pad_window(K, start, length)
        window_name = f"seq_{seq}_gap_{segment_index:03d}"
        work_dir = args.work_dir / window_name
        if args.force and work_dir.exists():
            shutil.rmtree(work_dir)
        (work_dir / "frames").mkdir(parents=True, exist_ok=True)
        dataset = WindowDataset(window_name, tracks, T_window, K_window, image_shape)
        cfg = load_config(args, window_name, work_dir)
        segment_seed_value = sequence_seed(args.seed, seq, segment_index)
        set_seed(segment_seed_value)
        hand_model, prior_path, optimizer_audit = run_released_stages(
            cfg, dataset, work_dir, device
        )
        points_c0, sides = prior_joints_c0(hand_model, prior_path, T_w2c, device)
        target_rows = np.flatnonzero(sides == target_side)
        if target_rows.size != 1:
            raise RuntimeError(
                f"seq_{seq}: expected one {( 'left', 'right')[target_side]} result, "
                f"sides={sides.tolist()}"
            )
        target_points = points_c0[int(target_rows[0])]
        target_frames = np.arange(
            int(segment["start"]), int(segment["end_exclusive"]), dtype=np.int64
        )
        local_frames = target_frames - start
        prediction[target_frames, target_side] = target_points[local_frames]
        valid[target_frames, target_side] = torch.isfinite(
            target_points[local_frames]
        ).flatten(1).all(-1)
        observed_window = np.flatnonzero(tracks[target_side]["observed_mask"])
        global_observed = observed_window + start
        global_observed = global_observed[global_observed < length]
        prediction[global_observed, target_side] = target_points[global_observed - start]
        valid[global_observed, target_side] = torch.isfinite(
            target_points[global_observed - start]
        ).flatten(1).all(-1)
        segment_audits.append(
            {
                "segment_index": segment_index,
                "target_start": int(segment["start"]),
                "target_end_exclusive": int(segment["end_exclusive"]),
                "side_index": target_side,
                "side": ("left", "right")[target_side],
                "window_start": start,
                "window_end_exclusive": min(start + CLIP_LENGTH, length),
                "track_sides": sorted(tracks),
                "two_hand_penetration_active": len(tracks) == 2,
                "seed": segment_seed_value,
                "prior_result": str(prior_path),
                "optimizers": optimizer_audit,
            }
        )
        print(
            f"[dynhamr-full] seq_{seq} gap={segment_index} "
            f"frames={segment['start']}:{segment['end_exclusive']} "
            f"hands={sorted(tracks)}",
            flush=True,
        )

    requested = torch.from_numpy(target)
    if bool((requested & ~valid).any()):
        missing = (requested & ~valid).nonzero().tolist()
        # Full refinement has the same two-sided accuracy scope as Stage-I HMP.
        missing_two_sided = []
        for frame, side in missing:
            if any(
                item["context"] == "two_sided"
                and int(item["side_index"]) == side
                and int(item["start"]) <= frame < int(item["end_exclusive"])
                for item in row["segments"]
            ):
                missing_two_sided.append((frame, side))
        if missing_two_sided:
            raise RuntimeError(f"seq_{seq}: missing full predictions {missing_two_sided[:20]}")
    atomic_npz(
        output_path,
        full_joints_c0=prediction.numpy(),
        full_valid=valid.numpy(),
        observed=observed,
        target=target,
    )
    atomic_json(audit_path, {"identity": identity, "segments": segment_audits})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dynhamr-root", type=Path, default=DEFAULT_DYNHAMR_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--hmp-dir", type=Path, default=DEFAULT_HMP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--optim-config", type=Path)
    parser.add_argument("--hmp-config", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root-iters", type=int, default=50)
    parser.add_argument("--smooth-iters", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in ("dynhamr_root", "manifest", "input_dir", "hmp_dir", "output_dir", "work_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    code = args.dynhamr_root / "dyn-hamr"
    args.optim_config = (
        args.optim_config.expanduser().resolve()
        if args.optim_config else code / "confs/optim_hot3d_fair_full.yaml"
    )
    args.hmp_config = (
        args.hmp_config.expanduser().resolve()
        if args.hmp_config else code / "HMP/hmp_config_hot3d_fair_full.yaml"
    )
    if args.hmp_config.parent != (code / "HMP").resolve():
        raise ValueError("--hmp-config must be a file inside Dyn-HaMR/dyn-hamr/HMP")
    if args.root_iters <= 0 or args.smooth_iters <= 0:
        raise ValueError("--root-iters and --smooth-iters must be positive")
    manifest = read_json(args.manifest)
    rows = selected_rows(manifest, args.seq, args.limit)
    required_assets = [
        args.manifest,
        args.optim_config,
        args.hmp_config,
        args.dynhamr_root / "_DATA/data/mano/MANO_RIGHT.pkl",
        args.dynhamr_root / "_DATA/hmp_model/mean-neutral-128-30fps.pt",
        args.dynhamr_root / "_DATA/hmp_model/std-neutral-128-30fps.pt",
        *(
            args.dynhamr_root / f"_DATA/hmp_model/results/model/{name}"
            for name in ("local_encoder.pth", "global_encoder.pth", "nemf.pth")
        ),
    ]
    missing_assets = [str(path) for path in required_assets if not path.is_file()]
    if missing_assets:
        raise FileNotFoundError(f"Missing Dyn-HaMR assets: {missing_assets}")
    prepared = sum((args.input_dir / f"seq_{row['seq']}.npz").is_file() for row in rows)
    hmp_ready = sum((args.hmp_dir / f"seq_{row['seq']}.npz").is_file() for row in rows)
    gaps = sum(
        segment["context"] == "two_sided"
        for row in rows for segment in row["segments"]
    )
    print(
        f"[dynhamr-full] checked sequences={len(rows)} gaps={gaps} "
        f"prepared_inputs={prepared}/{len(rows)} stage1_hmp={hmp_ready}/{len(rows)}",
        flush=True,
    )
    if args.check_only:
        return
    missing_inputs = [
        str(path)
        for row in rows
        for path in (
            args.input_dir / f"seq_{row['seq']}.npz",
            args.hmp_dir / f"seq_{row['seq']}.npz",
        )
        if not path.is_file()
    ]
    if missing_inputs:
        raise FileNotFoundError(f"Missing prepared/full Stage-I inputs: {missing_inputs[:20]}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Dyn-HaMR full refinement requires an available CUDA device")
    torch.cuda.set_device(device)
    add_dynhamr_paths(args.dynhamr_root)
    os.environ["DYNHAMR_MASK_OCCLUDED_OBJECTIVES"] = "1"
    for row in rows:
        run_row(row, args, device)


if __name__ == "__main__":
    main()
