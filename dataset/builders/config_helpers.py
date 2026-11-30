"""
轻量构建各种数据集
"""

import typing as t

from third_party.HandInfra.lib.utils.config import CN


def build_hoi4d_cfg(
    split: str = "train",
    data_mode: str = "3d_hp",
    data_root: str = "data",
    load_obj_on_init: bool = False,
    depth_source: str = "vggt",
) -> CN:
    """
    Args:
        split: "train" / "val" / "test" 等
        # data_mode: HandInfra 中的 DATA_MODE（如 "3d", "3d_hp", "3d_ho"...）
        data_root: 数据根目录
        load_obj_on_init: 是否在初始化时加载 CAD 模型（只做 hand 相关任务可以关掉）
    """
    UNDEFINED: t.Any = None

    hoi4d_base = dict(
        TYPE="HOI4DSingleHand",
        DATA_MODE=UNDEFINED,
        SPLIT_MODE="official",
        DATA_ROOT=data_root,
        DATA_SPLIT=UNDEFINED,
        LOAD_OBJ_ON_INIT=load_obj_on_init,
        DEPTH_SOURCE=depth_source,
    )

    transform = dict(
        TYPE="SimpleTransform3DHPose",
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )

    data_preset = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,  # 拿手的 bbx
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1920, 1080),
        CENTER_IDX=0,
        # REQUIRED_SIDE="right",
        # KEEP_OTHER_SIDE=True,
    )

    cfg = CN(hoi4d_base)
    cfg.DATA_PRESET = CN(data_preset)
    cfg.TRANSFORM = CN(transform)

    cfg.DATA_MODE = data_mode
    cfg.DATA_SPLIT = split
    return cfg


def build_oakink2_cfg(
    split: str = "train",
    data_mode: str = "3d_hp",
    data_root: str = "data",
    split_mode: str = "default_all",
    depth_source: str = "vggt",
) -> CN:
    """
    构建 OakInk2Bimanual 数据集的配置，对应 test_oakink2.py / test_oi2clip.py 里的默认写法。
    """
    UNDEFINED: t.Any = None

    base = dict(
        TYPE="OakInk2Bimanual",
        DATA_MODE=UNDEFINED,
        DATA_ROOT=data_root,
        DATA_SPLIT=UNDEFINED,
        SPLIT_MODE=split_mode,
        DEPTH_SOURCE=depth_source,
    )

    transform = dict(
        TYPE="SimpleTransform3DHPose",
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )

    data_preset = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1920, 1080),
        CENTER_IDX=0,
    )

    cfg = CN(base)
    cfg.DATA_PRESET = CN(data_preset)
    cfg.TRANSFORM = CN(transform)

    cfg.DATA_MODE = data_mode
    cfg.DATA_SPLIT = split
    return cfg


def build_oakink1_cfg(
    split: str = "train",
    data_mode: str = "3d_hp",
    data_root: str = "data",
    split_mode: str = "default",
    use_split_mv: bool = False,
    remove_bimanual: bool = True,
    depth_source: str = "vggt",
) -> CN:
    """
    构建 OakInk 单手数据集的配置，对应 test_oakink1.py。
    """
    UNDEFINED: t.Any = None

    base = dict(
        TYPE="OakInk",
        DATA_MODE=UNDEFINED,
        DATA_ROOT=data_root,
        DATA_SPLIT=UNDEFINED,
        SPLIT_MODE=split_mode,
        USE_SPLIT_MV=use_split_mv,
        REMOVE_BIMANUAL=remove_bimanual,
        DEPTH_SOURCE=depth_source,
    )

    transform = dict(
        TYPE="SimpleTransform3DHPose",
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )

    data_preset = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1920, 1080),
        CENTER_IDX=0,
    )

    cfg = CN(base)
    cfg.DATA_PRESET = CN(data_preset)
    cfg.TRANSFORM = CN(transform)

    cfg.DATA_MODE = data_mode
    cfg.DATA_SPLIT = split
    return cfg


def build_taco_cfg(
    split: str = "train",
    data_mode: str = "3d_hp",
    data_root: str = "data",
    test_set_index: int = 1,
    depth_source: str = "vggt",
) -> CN:
    """
    构建 TACOBimanual 数据集的配置，对应 test_taco.py。
    """
    UNDEFINED: t.Any = None

    base = dict(
        TYPE="TACOBimanual",
        DATA_ROOT=data_root,
        DATA_MODE=UNDEFINED,
        DATA_SPLIT=UNDEFINED,
        TEST_SET_INDEX=test_set_index,
        DEPTH_SOURCE=depth_source,
    )

    transform = dict(
        TYPE="SimpleTransform3DHPose",
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )

    data_preset = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1920, 1080),
        CENTER_IDX=0,
    )

    cfg = CN(base)
    cfg.DATA_PRESET = CN(data_preset)
    cfg.TRANSFORM = CN(transform)

    cfg.DATA_MODE = data_mode
    cfg.DATA_SPLIT = split
    return cfg


def build_hot3dclip_cfg(
    split: str = "train",
    data_mode: str = "3d_hp",
    data_root: str = "/inspire/qb-ilm/project/robot-body/public/qiuyang/dataset/hot3d_processed",
    depth_source: str = "da3",
    depth_root: str = "/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/hot3d",
    export_root: str | None = None,
    mano_assets_root: str = "/inspire/hdd/project/robot-body/yanglixin-p-yanglixin/qiuyang/gen_hand/assets/mano_v1_2",
    object_assets_root: str = "/inspire/qb-ilm/project/robot-body/public/qiuyang/dataset/hot3d-clips/object_models",
    first_frame_max_search: int = 50,
    min_motion_frames: int = 60,
    annot_info_max_frames: int = 8,
    use_annotation_cache: bool = True,
    rebuild_annotation_cache: bool = False,
    split_list_root: str = "/inspire/hdd/project/robot-body/yanglixin-p-yanglixin/qiuyang/gen_hand/assets/hot3d_splits",
    split_list_path: str | None = None,
) -> CN:
    """
    Build HOT3DClip config. DATA_ROOT points to the pinhole-preprocessed root
    produced by script/preprocess_hot3d_pinhole.py.
    """
    UNDEFINED: t.Any = None

    base = dict(
        TYPE="HOT3DCLIP",
        DATA_ROOT=data_root,
        PROCESSED_ROOT=data_root,
        DATA_MODE=UNDEFINED,
        DATA_SPLIT=UNDEFINED,
        DEPTH_SOURCE=depth_source,
        DEPTH_ROOT=depth_root,
        MANO_ASSETS_ROOT=mano_assets_root,
        FIRST_FRAME_MAX_SEARCH=first_frame_max_search,
        MIN_MOTION_FRAMES=min_motion_frames,
        ANNOT_INFO_MAX_FRAMES=annot_info_max_frames,
        USE_ANNOTATION_CACHE=use_annotation_cache,
        REBUILD_ANNOTATION_CACHE=rebuild_annotation_cache,
    )
    if split_list_path is not None:
        base["SPLIT_LIST_PATH"] = split_list_path
    if split_list_root is not None:
        base["SPLIT_LIST_ROOT"] = split_list_root
    if object_assets_root is not None:
        base["OBJECT_ASSETS_ROOT"] = object_assets_root
    if export_root is not None:
        base["EXPORT_ROOT"] = export_root

    transform = dict(
        TYPE="SimpleTransform3DHPose",
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )

    data_preset = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1408, 1408),
        CENTER_IDX=0,
    )

    cfg = CN(base)
    cfg.DATA_PRESET = CN(data_preset)
    cfg.TRANSFORM = CN(transform)

    cfg.DATA_MODE = data_mode
    cfg.DATA_SPLIT = split
    return cfg

def build_h2o_cfg(
    split: str = "train",
    data_mode: str = "3d_hp",
    data_root: str = "/inspire/dataset/h2o/v1",
    depth_scale: float = 0.001,
    export_root: str | None = None,
    mano_assets_root: str = "/inspire/hdd/project/robot-dna/ky26130/gen_hand/assets/mano_v1_2",
    object_assets_root: str | None = None,
    first_frame_min_ratio: float = 0.3,
    first_frame_max_search: int = 50,
    min_motion_frames: int = 60,
    annot_info_max_frames: int = 8,
    enable_depth_alignment: bool = True,
    enable_alignment_vis: bool = False,
) -> CN:
    """
    Build H2O ego-view config. DATA_ROOT points to the official H2O root and
    the adapter reads cam4 data directly.
    """
    UNDEFINED: t.Any = None

    base = dict(
        TYPE="H2O",
        DATA_ROOT=data_root,
        DATA_MODE=UNDEFINED,
        DATA_SPLIT=UNDEFINED,
        CAM_ID="cam4",
        DEPTH_SOURCE="h2o",
        DEPTH_SCALE=depth_scale,
        MANO_ASSETS_ROOT=mano_assets_root,
        FIRST_FRAME_MIN_RATIO=first_frame_min_ratio,
        FIRST_FRAME_MAX_SEARCH=first_frame_max_search,
        MIN_MOTION_FRAMES=min_motion_frames,
        ANNOT_INFO_MAX_FRAMES=annot_info_max_frames,
        ENABLE_DEPTH_ALIGNMENT=enable_depth_alignment,
        ENABLE_ALIGNMENT_VIS=enable_alignment_vis,
    )
    if export_root is not None:
        base["EXPORT_ROOT"] = export_root
    if object_assets_root is not None:
        base["OBJECT_ASSETS_ROOT"] = object_assets_root

    transform = dict(
        TYPE="SimpleTransform3DHPose",
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )

    data_preset = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1280, 720),
        CENTER_IDX=0,
    )

    cfg = CN(base)
    cfg.DATA_PRESET = CN(data_preset)
    cfg.TRANSFORM = CN(transform)

    cfg.DATA_MODE = data_mode
    cfg.DATA_SPLIT = split
    return cfg


def build_show3d_cfg(
    split: str = "train",
    source_split: str = "train",
    test_subjects: tuple[str, ...] | None = (
        "ASC023",
        "LSU826",
        "LYA722",
        "MHA016",
    ),
    data_root: str = "/inspire/dataset/show3d",
    hand_pose_root: str | None = None,
    export_root: str | None = (
        "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
        "mano_hand_transl_v6"
    ),
    cameras: tuple[str, ...] = ("headset0", "headset1"),
    frame_step: int = 2,
    confidence_threshold: float = 0.5,
    adjust_first_frame: bool = True,
    first_frame_min_ratio: float = 0.3,
    first_frame_max_search: int = 200,
    include_first_img: bool = True,
    use_packaged_timeline: bool = False,
    workers: int = 4,
    num_shards: int = 1,
    shard_id: int = 0,
    overwrite: bool = False,
) -> CN:
    """Build the config for the SHOW3D joints-only sequence dataset."""
    base = dict(
        TYPE="SHOW3D",
        DATA_ROOT=data_root,
        HAND_POSE_VERSION="v2",
        DATA_MODE="3d_hp",
        DATA_SPLIT=split,
        SOURCE_SPLIT=source_split,
        TEST_SUBJECTS=(
            None if test_subjects is None else list(test_subjects)
        ),
        CAMERAS=list(cameras),
        FRAME_STEP=frame_step,
        CONFIDENCE_THRESHOLD=confidence_threshold,
        ADJUST_FIRST_FRAME=adjust_first_frame,
        FIRST_FRAME_MIN_RATIO=first_frame_min_ratio,
        FIRST_FRAME_MAX_SEARCH=first_frame_max_search,
        INCLUDE_FIRST_IMG=include_first_img,
        USE_PACKAGED_TIMELINE=use_packaged_timeline,
        WORKERS=workers,
        NUM_SHARDS=num_shards,
        SHARD_ID=shard_id,
        OVERWRITE=overwrite,
    )
    if hand_pose_root is not None:
        base["HAND_POSE_ROOT"] = hand_pose_root
    if export_root is not None:
        base["EXPORT_ROOT"] = export_root

    cfg = CN(base)
    cfg.DATA_PRESET = CN(
        dict(
            USE_CACHE=False,
            USE_FULL_IMAGE=False,
            BBOX_EXPAND_RATIO=1.5,
            IMAGE_SIZE=(1024, 1280),
            CENTER_IDX=0,
        )
    )
    cfg.TRANSFORM = CN(
        dict(
            TYPE="SimpleTransform3DHPose",
            AUG=False,
            CENTER_JIT=0.0,
            SCALE_JIT=0.0,
            COLOR_JIT=0.0,
            ROT_JIT=0,
            ROT_PROB=0,
        )
    )
    return cfg


def build_egodex_cfg(
    split: str = "train",
    data_root: str = "/inspire/qb-ilm/project/robot-body/public/qiuyang/dataset/egodex-clips",
    depth_root: str | None = "/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/egodex",
    export_root: str | None = None,
    first_frame_min_ratio: float = 0.5,
    first_frame_max_search: int = 50,
    enable_depth_alignment: bool = False,
    enable_text_encoding: bool = False,
    text_model_name: str = "t5-small",
    min_motion_frames: int = 30,
    camera_transform: str = "c2w",
) -> CN:
    """
    Build EgoDex config for preprocessing EgoDex HDF5 sequences into packages.
    """
    base = dict(
        TYPE="EGODEX",
        DATA_ROOT=data_root,
        DEPTH_ROOT=depth_root,
        EXPORT_ROOT=export_root,
        FIRST_FRAME_MIN_RATIO=first_frame_min_ratio,
        FIRST_FRAME_MAX_SEARCH=first_frame_max_search,
        ENABLE_DEPTH_ALIGNMENT=enable_depth_alignment,
        ENABLE_TEXT_ENCODING=enable_text_encoding,
        TEXT_MODEL_NAME=text_model_name,
        MIN_MOTION_FRAMES=min_motion_frames,
        CAMERA_TRANSFORM=camera_transform,
    )

    transform = dict(
        TYPE="SimpleTransform3DHPose",
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )

    data_preset = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1920, 1080),
        CENTER_IDX=0,
    )

    cfg = CN(base)
    cfg.DATA_PRESET = CN(data_preset)
    cfg.TRANSFORM = CN(transform)

    cfg.DATA_MODE = "3d_hp"
    cfg.DATA_SPLIT = split
    return cfg



def build_dexycb_cfg(
    split: str = "train",
    data_mode: str = "3d_hpo",
    data_root: str = "/mnt/homes/qiuyang-ldap/Documents/HandInfra/data",
    setup: str = "s0",
    filter_invisible_hand: bool = True,
    load_obj_on_init: bool = False,
    export_root: str | None = None,
    adjust_first_frame: bool = False,
    first_frame_min_ratio: float = 1.0,
    first_frame_max_search: int = 50,
    hand_visible_min_ratio: float = 1e-6,
    min_motion_frames: int = 60,
    annot_info_max_frames: int = 8,
    depth_source: str = "origin",
    depth_root: str | None = None,
    hamer_root: str | None = None,
    hamer_mode: str = "bbx",
    hdf5_compression: str = "gzip",
) -> CN:
    """
    Build config for the sequence-level DexYCB package dataset.
    """
    UNDEFINED: t.Any = None

    base = dict(
        TYPE="DEXYCB",
        DATA_ROOT=data_root,
        DATA_MODE=UNDEFINED,
        DATA_SPLIT=UNDEFINED,
        SETUP=setup,
        FILTER_INVISIBLE_HAND=filter_invisible_hand,
        LOAD_OBJ_ON_INIT=load_obj_on_init,
        ADJUST_FIRST_FRAME=adjust_first_frame,
        FIRST_FRAME_MIN_RATIO=first_frame_min_ratio,
        FIRST_FRAME_MAX_SEARCH=first_frame_max_search,
        HAND_VISIBLE_MIN_RATIO=hand_visible_min_ratio,
        MIN_MOTION_FRAMES=min_motion_frames,
        ANNOT_INFO_MAX_FRAMES=annot_info_max_frames,
        DEPTH_SOURCE=depth_source,
        HAMER_MODE=hamer_mode,
        HDF5_COMPRESSION=hdf5_compression,
    )
    if export_root is not None:
        base["EXPORT_ROOT"] = export_root
    if depth_root is not None:
        base["DEPTH_ROOT"] = depth_root
    if hamer_root is not None:
        base["HAMER_ROOT"] = hamer_root

    transform = dict(
        TYPE="SimpleTransform3DHPose",
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )

    data_preset = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(640, 480),
        CENTER_IDX=0,
    )

    cfg = CN(base)
    cfg.DATA_PRESET = CN(data_preset)
    cfg.TRANSFORM = CN(transform)

    cfg.DATA_MODE = data_mode
    cfg.DATA_SPLIT = split
    return cfg
