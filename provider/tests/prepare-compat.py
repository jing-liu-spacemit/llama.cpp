"""Feed actual v1 prepare output from an ordinary-file fixture to the native reader."""
import runpy
import subprocess
import sys
from pathlib import Path

suite = runpy.run_path("tools/k3-moe/test_prepare.py")
test = suite["Transaction"]()
try:
    test.setUp()
    test.prepare()
    subprocess.run([sys.argv[1], str(test.model) + ".k3-tensor.json", test.policy], check=True)
finally:
    test.doCleanups()
