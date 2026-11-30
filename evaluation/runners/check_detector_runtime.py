"""Isolated YOLO GPU preflight: Ultralytics may mutate its process environment."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-devices", type=int, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from ultralytics import YOLO

    count = torch.cuda.device_count()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if count != args.expected_devices:
        raise RuntimeError(f"Training requests {args.expected_devices} GPUs but torch sees {count}; CUDA_VISIBLE_DEVICES={visible}")
    for index in range(count):
        torch.cuda.get_device_properties(index)
    print(f"[gpu-preflight] visible={visible}; actual_devices={count}; all requested device IDs accessible", flush=True)
    root = Path(__file__).resolve().parents[2]
    model = YOLO(str(root / "thirdparty/HaWoR/weights/external/detector.pt"))
    # Passing a torch.device avoids Ultralytics rewriting physical GPU IDs.
    # Process isolation additionally protects the parent from library side effects.
    model.predict(np.zeros((64, 64, 3), dtype=np.uint8), imgsz=64, device=torch.device("cuda:0"), verbose=False)
    torch.cuda.synchronize()
    print(f"[detector-preflight] passed in isolated process: torch={torch.__version__}; GPU={torch.cuda.get_device_name(0)}", flush=True)


if __name__ == "__main__":
    main()
