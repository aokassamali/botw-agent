import shutil
import subprocess
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "botw/cloud/build_port.sh"


def test_build_port_help(tmp_path):
    bash = shutil.which("bash")
    subprocess.run([bash, "-n", SCRIPT], check=True)
    # Help must work before even looking for Git, apt, or the game directories.
    run = subprocess.run(
        [bash, SCRIPT, "--help"], cwd=tmp_path, env={"PATH": str(tmp_path)},
        text=True, capture_output=True, check=True, timeout=5,
    )
    assert run.stdout.startswith("Usage: build_port.sh")
    for option in ("--root", "--port-dir", "--tag", "--skip-packages",
                   "--skip-gamecode", "--force-gamecode", "--patches"):
        assert option in run.stdout
    assert not list(tmp_path.iterdir())
