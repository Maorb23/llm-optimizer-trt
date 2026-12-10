"""Optional real AutomationBench smoke; needs its separate locked environment."""

import os
import subprocess
from pathlib import Path

import pytest


def test_locked_upstream_harness():
    checkout = os.environ.get("AUTOMATIONBENCH_CHECKOUT")
    python = os.environ.get("AUTOMATIONBENCH_PYTHON")
    if not checkout or not python:
        pytest.skip("Set AUTOMATIONBENCH_CHECKOUT and AUTOMATIONBENCH_PYTHON")
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [python, str(Path(__file__).with_name("automationbench_fixture.py")), checkout],
        check=True,
        timeout=120,
        env={
            **os.environ,
            "PYTHONPATH": str(root / "src"),
            "CUDA_VISIBLE_DEVICES": "",
            "AUTOMATIONBENCH_STRICT_ASSERTIONS": "1",
            "PYTHONHASHSEED": "0",
        },
    )
