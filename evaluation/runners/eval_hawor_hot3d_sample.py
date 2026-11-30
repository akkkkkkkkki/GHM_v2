from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.hawor_hot3d_sample import *  # noqa: F401,F403
from script.eval_metrics.hawor_hot3d_sample import main


if __name__ == "__main__":
    main()
