"""Convenience launcher for the AquaVision ViT-GWO web application.

Automatically delegates to Python 3.12 (with CUDA PyTorch & FastAPI) if invoked
from another Python interpreter such as Python 3.14.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY312 = Path(r"C:\Users\ankit\AppData\Local\Programs\Python\Python312\python.exe")


def main() -> int:
    if sys.version_info[:2] != (3, 12) and PY312.exists() and os.environ.get("AQUAVISION_REEXEC") != "1":
        print(f"Switching from Python {sys.version_info.major}.{sys.version_info.minor} to Python 3.12 ({PY312})...")
        env = os.environ.copy()
        env["AQUAVISION_REEXEC"] = "1"
        return subprocess.call([str(PY312), str(Path(__file__).resolve()), *sys.argv[1:]], env=env, cwd=str(ROOT))

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import uvicorn

    print("Starting AquaVision ViT-GWO Web App at http://127.0.0.1:8000 ...")
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
