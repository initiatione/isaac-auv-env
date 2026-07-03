"""在项目外部注册 WarpAUV 任务，然后委托 IsaacLab 官方 RSL-RL 训练脚本运行。

这个入口用于保持 IsaacLab 安装目录干净：不需要把本项目软链接到
``IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct`` 下面。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = Path(__file__).resolve().parent
ISAACLAB_ROOT = Path(os.environ.get("ISAACLAB_PATH", "/home/liuchf/IsaacLab")).expanduser()
OFFICIAL_TRAIN_SCRIPT = ISAACLAB_ROOT / "scripts/reinforcement_learning/rsl_rl/train.py"

if not OFFICIAL_TRAIN_SCRIPT.exists():
    raise FileNotFoundError(f"找不到 IsaacLab 官方训练脚本: {OFFICIAL_TRAIN_SCRIPT}")

for path in (str(WORKFLOW_DIR), str(PROJECT_ROOT), str(OFFICIAL_TRAIN_SCRIPT.parent)):
    if path not in sys.path:
        sys.path.insert(0, path)

sys.argv[0] = str(OFFICIAL_TRAIN_SCRIPT)

source = OFFICIAL_TRAIN_SCRIPT.read_text()
source = source.replace(
    "import isaaclab_tasks  # noqa: F401",
    "import isaaclab_tasks  # noqa: F401\nimport register_warpauv  # noqa: F401",
    1,
)

code = compile(source, str(OFFICIAL_TRAIN_SCRIPT), "exec")
exec_globals = {
    "__file__": str(OFFICIAL_TRAIN_SCRIPT),
    "__name__": "__main__",
    "__package__": None,
}
exec(code, exec_globals)
