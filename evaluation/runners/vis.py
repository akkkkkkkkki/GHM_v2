# script/vis_seq.py
import argparse
import cv2
import numpy as np
import torch

from lib.utils.config import CN
from lib.utils.transform import persp_project
from lib.viztools.opendr_renderer import OpenDRRenderer
from lib.viztools.misc import ColorsMap as CMap
from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from dataset.hoi4d import HOI4D
from dataset.oakink2clip import OAKINK2CLIP

UNDEFINED = None


def build_hoi4d():
    HOI4D_HAND_OBJ = dict(
        TYPE="HOI4DSingleHand",
        DATA_MODE=UNDEFINED,
        SPLIT_MODE="official",
        DATA_ROOT="data",
        DATA_SPLIT=UNDEFINED,
        LOAD_OBJ_ON_INIT=True,
    )
    TRANSFORM = dict(
        TYPE=UNDEFINED,
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )
    DATA_PRESET = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1920, 1080),
        CENTER_IDX=0,
    )

    cfg = CN(HOI4D_HAND_OBJ)
    cfg.DATA_PRESET = CN(DATA_PRESET)
    cfg.TRANSFORM = CN(TRANSFORM)
    cfg.DATA_MODE = "3d+pose"
    cfg.DATA_SPLIT = "train"
    cfg.TRANSFORM.TYPE = "SimpleTransform3DPlusPose"

    return HOI4D(cfg)


def build_oakink2clip():
    OAKINK2_3D_HAND_OBJ = dict(
        TYPE="OakInk2Bimanual",  # cfg 里还是这个，实例化用的是 OAKINK2CLIP
        DATA_MODE=UNDEFINED,
        DATA_ROOT="data",
        DATA_SPLIT=UNDEFINED,
        SPLIT_MODE="default_all",
    )
    TRANSFORM = dict(
        TYPE=UNDEFINED,
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )
    DATA_PRESET = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1920, 1080),
        CENTER_IDX=0,
    )

    cfg = CN(OAKINK2_3D_HAND_OBJ)
    cfg.DATA_PRESET = CN(DATA_PRESET)
    cfg.TRANSFORM = CN(TRANSFORM)
    cfg.DATA_MODE = "3d+pose"
    cfg.DATA_SPLIT = "train"
    cfg.TRANSFORM.TYPE = "SimpleTransform3DPlusPose"

    return OAKINK2CLIP(cfg)


def to_numpy_img(img_t):
    if isinstance(img_t, torch.Tensor):
        img = img_t.detach().cpu().numpy()
    else:
        img = img_t

    # (H, W, 3) / (3, H, W) 都兼容一下
    if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[-1] not in (3, 4):
        img = np.transpose(img, (1, 2, 0))

    img = img.astype(np.uint8)
    return img


def draw_world_sequence(sample, ds=None, max_frames=4):
    """
    在 world 坐标系下可视化一条 sequence：
        - 堆叠多帧的 hand mesh（只用 mano_params_w）
        - 相机在 world 中的轨迹（由 T_w2c 决定）
        - 下方附一张原始 2D 图（第一帧），方便对比
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    mano_params_w = sample.get("mano_params_w")
    T_w2c = sample.get("T_w2c")
    imgseq = sample["imgseq"]
    meta = sample.get("meta", {})

    if mano_params_w is None or T_w2c is None or ds is None:
        print("[draw_world_sequence] missing world params or dataset handle, skip.")
        return

    if isinstance(imgseq, torch.Tensor):
        img0 = to_numpy_img(imgseq[0])
    else:
        img0 = to_numpy_img(imgseq[0])

    pose_w_all = mano_params_w["pose"]          # (F, 2, 45)
    go_w_all = mano_params_w["global_orient"]   # (F, 2, 3)
    shape_w_all = mano_params_w["shape"]        # (F, 2, 10)
    transl_w_all = mano_params_w["transl"]      # (F, 2, 3)

    if isinstance(pose_w_all, torch.Tensor):
        pose_w_all = pose_w_all.detach()
        go_w_all = go_w_all.detach()
        shape_w_all = shape_w_all.detach()
        transl_w_all = transl_w_all.detach()

    if isinstance(T_w2c, torch.Tensor):
        Tw2c_np = T_w2c.detach().cpu().numpy()
    else:
        Tw2c_np = np.asarray(T_w2c)

    F = pose_w_all.shape[0]
    n_frames = min(F, max_frames)
    # 均匀采样若干帧
    frame_indices = np.linspace(0, F - 1, num=n_frames, dtype=int).tolist()

    meshes_world = []   # list of (verts_w_np, faces_np, side, frame_idx)

    for f in frame_indices:
        for side in range(2):
            go_w = go_w_all[f, side]
            pose_w = pose_w_all[f, side]
            shape_w = shape_w_all[f, side]
            transl_w = transl_w_all[f, side]

            if torch.allclose(go_w, torch.zeros_like(go_w)) and torch.allclose(
                pose_w, torch.zeros_like(pose_w)
            ):
                continue

            theta_w = torch.cat([go_w, pose_w], dim=-1)[None, :]
            beta_w = shape_w[None, :]
            mano_layer = ds.HOI4D_mano_left if side == 0 else ds.HOI4D_mano_right
            mano_out_w = mano_layer(theta_w, beta_w)
            verts_w = mano_out_w.verts[0] + transl_w.unsqueeze(0)  # (778, 3)
            verts_w_np = verts_w.detach().cpu().numpy()
            faces_np = mano_layer.get_mano_closed_faces().detach().cpu().numpy()
            meshes_world.append((verts_w_np, faces_np, side, f))

    if not meshes_world:
        print("[draw_world_sequence] nothing to plot (verts empty).")
        return

    fig = plt.figure(figsize=(8, 10))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1])

    # 上面：world-space 3D 可视化
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax.set_title(f"World view (hands only): {meta.get('dataset_id', '')} seq_idx={meta.get('seq_idx', '')}")

    # 手 mesh：每隔若干帧画一个 mesh（半透明）
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    all_verts_concat = []

    for verts_w_np, faces_np, side, f_idx in meshes_world:
        color = np.array([0.0, 0.8, 0.8]) if side == 0 else np.array([0.8, 0.4, 0.8])
        polys = verts_w_np[faces_np]  # (Nf, 3, 3)
        rgba = np.append(color, 0.15)  # 面和边都用带 alpha 的颜色
        mesh = Poly3DCollection(
            polys,
            facecolors=rgba,
            edgecolors=rgba,
            linewidths=0.3,
        )
        ax.add_collection3d(mesh)
        all_verts_concat.append(verts_w_np)

        # 在每个 mesh 上标注其对应的帧编号，方便对照 sequence
        center = verts_w_np.mean(axis=0)
        ax.text(
            center[0],
            center[1],
            center[2],
            f"{f_idx}",
            color="black",
            fontsize=8,
        )

    # 轴范围设置成立方体，方便观察
    all_verts_concat_np = np.concatenate(all_verts_concat, axis=0)
    all_pts = all_verts_concat_np
    min_xyz = all_pts.min(axis=0)
    max_xyz = all_pts.max(axis=0)
    center = (min_xyz + max_xyz) / 2.0
    span = (max_xyz - min_xyz).max() * 0.6
    if span <= 0:
        span = 1.0
    for i, axis in enumerate([ax.set_xlim, ax.set_ylim, ax.set_zlim]):
        axis(center[i] - span, center[i] + span)

    ax.set_xlabel("X_w")
    ax.set_ylabel("Y_w")
    ax.set_zlabel("Z_w")
    ax.view_init(elev=20, azim=-60)
    ax.legend(loc="upper right")

    # 下面：原始 2D 图（第一帧）
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.imshow(cv2.cvtColor(img0, cv2.COLOR_BGR2RGB))
    ax2.set_axis_off()
    ax2.set_title("First frame (for reference)")

    plt.tight_layout()
    plt.show()

def draw_sequence(sample, ds=None, pause_ms=0, scale=0.5):
    """
    sample: 你现在 build 的 clip_info:
        - 'imgseq': (F, H, W, 3)
        - 'kp2d':   (F, 2, 21, 2)
        - 'bbx_xys': (F, 2, 3)
        - 'T_w2c':  (F, 4, 4)
        - 'cam_angvel': (F, 6)
        - 'mano_params_c': dict  # HOI4D: MANO pose/shape/transl，用来重建 mesh
    """
    imgseq = sample["imgseq"]
    kp2d = sample.get("kp2d")
    bbx = sample.get("bbx_xys")
    T_w2c = sample.get("T_w2c")
    cam_angvel = sample.get("cam_angvel")
    mano_params_c = sample.get("mano_params_c")
    meta = sample.get("meta", {})

    # 根据 dataset_id 选择相机内参字段，避免对 Tensor 做布尔判断
    dataset_id = meta.get("dataset_id", "")
    if dataset_id == "hoi4d":
        K_full = sample.get("K_fulling", None)
    elif dataset_id == "oakink2clip":
        K_full = sample.get("K_fullimg", None)
    else:
        K_full = None

    # OpenDR renderer for MANO mesh (only if we actually have MANO params)
    renderer = OpenDRRenderer() if mano_params_c is not None else None

    # ====== 预先构建 camera trajectory 小窗 ======
    traj_window = None
    if T_w2c is not None:
        if isinstance(T_w2c, torch.Tensor):
            Tw2c_np = T_w2c.detach().cpu().numpy()
        else:
            Tw2c_np = np.asarray(T_w2c)

        if Tw2c_np.ndim == 3 and Tw2c_np.shape[1:] == (4, 4):
            # world->cam: x_c = R x_w + t; camera center c_w = -R^T t
            R = Tw2c_np[:, :3, :3]
            t = Tw2c_np[:, :3, 3]
            cam_centers = -np.einsum("fij,fj->fi", np.transpose(R, (0, 2, 1)), t)  # (F, 3)

            # 用 x-z 做俯视图
            traj = cam_centers[:, [0, 2]]  # (F, 2)
            # 归一化到 [margin, size-margin]
            size = 200
            margin = 10
            min_xy = traj.min(axis=0)
            max_xy = traj.max(axis=0)
            span = max_xy - min_xy
            span[span < 1e-6] = 1.0
            norm_xy = (traj - min_xy) / span  # [0,1]
            pts = norm_xy * (size - 2 * margin) + margin
            pts = pts.astype(np.int32)

            traj_window = {
                "size": size,
                "margin": margin,
                "pts": pts,
            }

    # ====== 预先构建 cam_angvel 曲线小窗 ======
    angvel_window = None
    if cam_angvel is not None:
        if isinstance(cam_angvel, torch.Tensor):
            ang = cam_angvel.detach().cpu().numpy()
        else:
            ang = np.asarray(cam_angvel)

        if ang.ndim == 2:
            mag = np.linalg.norm(ang, axis=1)  # (F,)
            if mag.max() > 0:
                mag = mag / mag.max()
            h_av, w_av = 80, 200
            margin = 10
            angvel_window = {
                "mag": mag,
                "h": h_av,
                "w": w_av,
                "margin": margin,
            }

    if isinstance(imgseq, torch.Tensor):
        F = imgseq.shape[0]
    else:
        F = len(imgseq)

    for f in range(F):
        img = to_numpy_img(imgseq[f])
        canvas = img.copy()

        # 先画 bbox（根据 center + scale 简单画个正方形），放在最底层
        if bbx is not None:
            box = bbx[f]
            if isinstance(box, torch.Tensor):
                box = box.detach().cpu().numpy()
            for side in range(box.shape[0]):
                cx, cy, s = box[side]
                cx, cy, s = float(cx), float(cy), float(s)
                half = s / 2.0
                x1, y1 = int(cx - half), int(cy - half)
                x2, y2 = int(cx + half), int(cy + half)
                color = (255, 0, 0) if side == 0 else (255, 255, 0)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)

        # 用 MANO params 重建 3D 手 mesh，并用 OpenDRRenderer 画在当前图像上
        if (
            ds is not None
            and mano_params_c is not None
            and hasattr(ds, "HOI4D_mano_left")
            and hasattr(ds, "HOI4D_mano_right")
            and K_full is not None
            and renderer is not None
        ):
            pose_all = mano_params_c["pose"]          # (F, 2, 45)
            go_all = mano_params_c["global_orient"]   # (F, 2, 3)
            shape_all = mano_params_c["shape"]        # (F, 2, 10)
            transl_all = mano_params_c["transl"]      # (F, 2, 3)

            if isinstance(pose_all, torch.Tensor):
                pose_all = pose_all.detach()
                go_all = go_all.detach()
                shape_all = shape_all.detach()
                transl_all = transl_all.detach()

            if isinstance(K_full, torch.Tensor):
                K_f = K_full[min(f, K_full.shape[0] - 1)].detach().cpu().numpy()
            else:
                K_arr = np.asarray(K_full)
                K_f = K_arr[min(f, K_arr.shape[0] - 1)]

            for side in range(2):
                # side: 0=left, 1=right；如果这一侧完全是 0，可以直接跳过
                go = go_all[f, side]
                pose = pose_all[f, side]
                shape = shape_all[f, side]
                transl = transl_all[f, side]

                if torch.allclose(go, torch.zeros_like(go)) and torch.allclose(
                    pose, torch.zeros_like(pose)
                ):
                    continue

                theta = torch.cat([go, pose], dim=-1)[None, :]   # (1, 48)
                beta = shape[None, :]                            # (1, 10)

                mano_layer = ds.HOI4D_mano_left if side == 0 else ds.HOI4D_mano_right
                mano_out = mano_layer(theta, beta)

                # MANO mesh 顶点（camera 坐标系）
                verts_c = mano_out.verts[0] + transl.unsqueeze(0)  # (778, 3)
                verts_c_np = verts_c.detach().cpu().numpy()

                # MANO faces（固定拓扑）
                hand_faces = mano_layer.get_mano_closed_faces().detach().cpu().numpy()

                # 颜色：左手浅青，右手浅粉（降低饱和度，避免太抢眼）
                v_color = np.array(CMap["lightcyan"] if side == 0 else CMap["lightpink"])

                # 用 OpenDRRenderer 把 mesh 渲染到当前 canvas 上
                canvas = renderer(
                    verts_c_np,
                    hand_faces,
                    K_f,
                    img=canvas,
                    vertex_color=v_color,
                )

        # 再画 hand 2D keypoints，叠在 mesh 上方便对齐
        if kp2d is not None:
            kp = kp2d[f]
            if isinstance(kp, torch.Tensor):
                kp = kp.detach().cpu().numpy()  # (2, 21, 2)
            # side: 0 = left, 1 = right（你这边约定）
            for side in range(kp.shape[0]):
                # 更亮一点的颜色：左手偏黄，右手偏橙
                color = (0, 255, 255) if side == 0 else (0, 165, 255)
                for j in range(kp.shape[1]):
                    x, y = kp[side, j]
                    x, y = int(x), int(y)
                    cv2.circle(canvas, (x, y), 3, color, -1)

        # 画 object point（如果有的话）
        if ds is not None and isinstance(sample, dict) and "meta" in sample:
            dataset_id = meta.get("dataset_id")

            if dataset_id == "hoi4d" and hasattr(ds, "points"):
                # HOI4D: self.points 的 key 是 clip_id
                _, clip_id = meta.get("clip_id", (None, None))
                if clip_id in getattr(ds, "points", {}):
                    xy = ds.points[clip_id]
                    if isinstance(xy, torch.Tensor):
                        xy = xy.detach().cpu().numpy()
                    x_obj, y_obj = int(xy[0]), int(xy[1])
                    cv2.drawMarker(
                        canvas,
                        (x_obj, y_obj),
                        (0, 0, 255),
                        markerType=cv2.MARKER_TILTED_CROSS,
                        markerSize=16,
                        thickness=2,
                    )

        # 写 meta 信息
        dataset_id = meta.get("dataset_id", "")
        text_line1 = f"{dataset_id} frame {f}/{F-1}"
        cv2.putText(
            canvas,
            text_line1,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        # dataset 特定的 meta 行
        meta_line2 = ""
        if dataset_id == "hoi4d":
            _, seq_name = meta.get("seq_id", (None, ""))
            _, clip_id = meta.get("clip_id", (None, ""))
            hand_side = meta.get("hand_side", "")
            meta_line2 = f"{seq_name} | clip:{clip_id} | hand:{hand_side}"
        elif dataset_id == "oakink2clip":
            seq_token = meta.get("seq_token", "")
            seq_idx = meta.get("seq_idx", "")
            handside = meta.get("handside", "")
            meta_line2 = f"{seq_token} | seq_idx:{seq_idx} | hand:{handside}"

        if meta_line2:
            cv2.putText(
                canvas,
                meta_line2,
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        # imgseq 是 RGB，cv2 需要 BGR
        canvas_bgr = canvas[:, :, ::-1]
        h, w = canvas_bgr.shape[:2]
        canvas_small = cv2.resize(
            canvas_bgr, (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
        cv2.imshow("sequence", canvas_small)

        # camera trajectory 小窗
        if traj_window is not None:
            size = traj_window["size"]
            pts = traj_window["pts"]
            traj_img = np.ones((size, size, 3), dtype=np.uint8) * 255
            # 全轨迹灰色折线
            if pts.shape[0] >= 2:
                cv2.polylines(traj_img, [pts], isClosed=False, color=(180, 180, 180), thickness=1)
            # 当前帧位置红点
            if 0 <= f < pts.shape[0]:
                x_c, y_c = int(pts[f, 0]), int(pts[f, 1])
                cv2.circle(traj_img, (x_c, y_c), 3, (0, 0, 255), -1)
            cv2.putText(
                traj_img,
                "cam traj (top view)",
                (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1,
            )
            cv2.imshow("cam_traj", traj_img)

        # cam_angvel 曲线小窗（整条 seq）
        if angvel_window is not None:
            mag = angvel_window["mag"]
            h_av = angvel_window["h"]
            w_av = angvel_window["w"]
            margin = angvel_window["margin"]

            av_img = np.ones((h_av, w_av, 3), dtype=np.uint8) * 255
            cv2.putText(
                av_img,
                "cam angvel",
                (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1,
            )
            if len(mag) > 1:
                xs = np.linspace(margin, w_av - margin, len(mag)).astype(np.int32)
                ys = (h_av - margin) - (h_av - 2 * margin) * mag
                ys = ys.astype(np.int32)
                pts_av = np.stack([xs, ys], axis=1)
                cv2.polylines(av_img, [pts_av], isClosed=False, color=(150, 150, 150), thickness=1)

                # 当前帧竖线高亮
                if 0 <= f < len(mag):
                    x_cur = int(xs[f])
                    cv2.line(
                        av_img,
                        (x_cur, h_av - margin),
                        (x_cur, int(ys[f])),
                        (0, 0, 255),
                        2,
                    )
            cv2.imshow("cam_angvel", av_img)

        # pause_ms==0 时，按任意键下一帧，q 退出
        key = cv2.waitKey(pause_ms)
        if key & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["hoi4d", "oi2"],
        default="hoi4d",
        help="可视化 HOI4D 或 OAKINK2CLIP",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="第几个 clip（从 0 开始）",
    )
    parser.add_argument(
        "--pause",
        type=int,
        default=0,
        help="cv2.waitKey 的时间，0=逐帧按键，>0=自动播放(ms)",
    )
    parser.add_argument(
        "--view",
        type=str,
        default="img",
        choices=["img", "world"],
        help="img: 2D 序列 + mesh/kp overlay; world: world 坐标下的手 mesh 轨迹 + 相机轨迹",
    )
    args = parser.parse_args()

    if args.dataset == "hoi4d":
        ds = build_hoi4d()
    else:
        ds = build_oakink2clip()

    print("num clips:", len(ds))

    sample = ds[args.index]
    # 看一下 meta 信息，确认是哪个 sequence
    if isinstance(sample, dict) and "meta" in sample:
        print("meta:", sample["meta"])

    if args.view == "world":
        draw_world_sequence(sample, ds=ds)
    else:
        draw_sequence(sample, ds=ds, pause_ms=args.pause)


if __name__ == "__main__":
    main()
