from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _run(command: list[str]) -> str:
    """Run a shell command and return text output (or readable error string)."""
    try:
        return subprocess.check_output(command, text=True).strip()
    except Exception as exc:
        return f"unavailable ({type(exc).__name__}: {exc})"


def _package_version(package_name: str) -> str:
    """Return installed package version or a NOT_INSTALLED marker."""
    try:
        module = __import__(package_name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception as exc:
        return f"NOT_INSTALLED ({type(exc).__name__}: {exc})"


def main() -> None:
    """Print an environment snapshot used in project setup reports."""
    project_root = Path(__file__).resolve().parents[1]
    disk = shutil.disk_usage(project_root)

    report: dict[str, object] = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _run(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_bytes": _run(["sysctl", "-n", "hw.memsize"]),
        "disk_total_bytes": disk.total,
        "disk_used_bytes": disk.used,
        "disk_free_bytes": disk.free,
        "packages": {
            "torch": _package_version("torch"),
            "datasets": _package_version("datasets"),
            "tokenizers": _package_version("tokenizers"),
            "numpy": _package_version("numpy"),
            "matplotlib": _package_version("matplotlib"),
            "pytest": _package_version("pytest"),
        },
    }

    try:
        import torch

        report["torch_mps_built"] = bool(torch.backends.mps.is_built())
        report["torch_mps_available"] = bool(torch.backends.mps.is_available())
    except Exception as exc:
        report["torch_mps_status"] = f"unavailable ({type(exc).__name__}: {exc})"

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
