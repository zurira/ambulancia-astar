"""Runs test_core.py and writes full output to test_core_out2.txt."""
import subprocess, sys, pathlib

result = subprocess.run(
    [sys.executable, "-m", "pytest", "tests/test_core.py", "-v", "--tb=short"],
    capture_output=True,
    text=True,
    cwd=str(pathlib.Path(__file__).parent),
    timeout=600,
)
out = result.stdout + result.stderr
pathlib.Path("test_core_out2.txt").write_text(out, encoding="utf-8")
print(out)
sys.exit(result.returncode)
