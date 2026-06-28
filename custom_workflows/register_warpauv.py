from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE_NAME = "isaac_auv_env"
_INIT_FILE = _PROJECT_ROOT / "__init__.py"

if _PACKAGE_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        _PACKAGE_NAME,
        _INIT_FILE,
        submodule_search_locations=[str(_PROJECT_ROOT)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load WarpAUV task registration from {_INIT_FILE}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[_PACKAGE_NAME] = module
    spec.loader.exec_module(module)
