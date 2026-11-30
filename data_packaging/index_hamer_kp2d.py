"""Expose completed kp2d caches through readable dataset/branch/split paths."""

import argparse
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.hand_dataset import infer_package_split
from script.extend_hamer_kp2d_eval import branch_for, namespace_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--view-root", type=Path)
    parser.add_argument("--experiment", type=Path)
    args = parser.parse_args()
    root = args.output_root.resolve()
    view = (args.view_root or root.parent / "hamer_kp2d").absolute()
    plan = json.loads((root / "plan.json").read_text())
    validation = json.loads((root / "validation.json").read_text())
    if validation["errors"] or validation["checked"] != plan["unique_jobs"]:
        raise ValueError("Validate the complete manifest before publishing its readable index")
    entries = []
    for visual_root_text, output_root_text in plan["output_roots"].items():
        visual_root, output_root = Path(visual_root_text), Path(output_root_text)
        branch = branch_for(visual_root)
        for dataset_dir in sorted(output_root.iterdir()):
            if not dataset_dir.is_dir():
                continue
            namespace = namespace_for(visual_root, dataset_dir.name)
            for split in ("train", "test", "val"):
                target = dataset_dir / split
                files = list(target.glob("*.h5"))
                if not files:
                    continue
                link = view / branch / namespace / split
                link.parent.mkdir(parents=True, exist_ok=True)
                if link.exists() or link.is_symlink():
                    if not link.is_symlink() or link.resolve() != target.resolve():
                        raise ValueError(f"Existing index path points elsewhere: {link}")
                else:
                    link.symlink_to(target.resolve(), target_is_directory=True)
                entries.append({"dataset": namespace, "branch": branch, "split": split,
                                "files": len(files), "directory": str(link),
                                "visual_root": str(visual_root),
                                "visual_dir": str(visual_root / dataset_dir.name / split),
                                "storage_dir": str(target.resolve())})
    coverage = {"coordinate_space": "full_image_pixels", "normalization_applied": False,
                "files": plan["unique_jobs"], "entries": entries, "notes": plan.get("eval_notes", {})}
    (view / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    (view / "README.txt").write_text(
        "kp2d 数据入口：<yolo 或 gt_aug>/<数据集>/<train、test 或 val>/*.h5\n"
        "kp2d 形状为 (帧数, 2, 21, 3)：原图像素 x、y、预测有效标记。\n"
        "预处理没有调用模型 normalize，也没有加噪。normalize 由模型输入阶段处理。\n"
        "手槽位为 [left, right]。框和图像特征来自对应的原始 HaMeR 特征缓存。\n"
        "这些目录是指向已生成数据的软链接；coverage.json 列出各数据集数量及实际存储位置。\n"
    )
    if args.experiment:
        cfg = OmegaConf.load(args.experiment)
        for split in ("train", "val"):
            for source in cfg.data[f"{split}_sources"]:
                if not source.get("force_no_text", False):
                    continue
                package_split = infer_package_split(Path(source.data_dir))
                for choice in source.visual_condition.choices:
                    candidates = [entry for entry in entries
                                  if Path(entry["visual_root"]).resolve() == Path(choice.root).resolve()
                                  and entry["split"] == package_split]
                    # Root sharing is common; use the original companion path
                    # to identify the dataset below that visual root.
                    current_root = Path(choice.kp2d_root)
                    matched = [entry for entry in candidates
                               if Path(entry["storage_dir"]).is_relative_to(current_root.resolve())
                               or Path(entry["directory"]).parent == current_root]
                    if len(matched) > 1:
                        matched = [entry for entry in matched
                                   if entry["dataset"] in source.name]
                    if len(matched) != 1:
                        raise ValueError(f"Cannot identify kp2d dataset for {source.name}: {matched}")
                    choice.kp2d_root = str(Path(matched[0]["directory"]).parent)
        OmegaConf.save(cfg, args.experiment)
    print(f"[index] {view}: files={coverage['files']} split-directories={len(entries)}", flush=True)


if __name__ == "__main__":
    main()
