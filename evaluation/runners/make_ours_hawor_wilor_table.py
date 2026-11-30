from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.make_ours_hawor_wilor_table import *  # noqa: F401,F403
from script.eval_metrics.make_ours_hawor_wilor_table import main


if __name__ == "__main__":
    main()
