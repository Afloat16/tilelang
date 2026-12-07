import subprocess
import sys
from pathlib import Path


def test_autodd_module_help_runs_with_light_import():
    repo_root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-m", "tilelang.autodd", "--help"],
        cwd=repo_root,
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "Delta-debug the provided Python source" in result.stdout


def test_autodd_runner_reduces_programs_with_script_context(tmp_path):
    repo_root = Path(__file__).resolve().parents[3]
    source = tmp_path / "source.py"
    output = tmp_path / "reduced.py"
    source.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "unused_padding = list(range(20))\n"
        "if __name__ == '__main__':\n"
        "    raise RuntimeError('script-context:' + Path(__file__).suffix + ':' + str(len(sys.argv)))\n",
        encoding="utf-8",
    )
    failure = "script-context:.py:1"
    original = subprocess.run([sys.executable, str(source)], capture_output=True, text=True, timeout=10, check=False)
    assert original.returncode != 0
    assert failure in original.stderr

    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tilelang" / "autodd.py"),
            str(source),
            "--err-msg",
            failure,
            "--timeout",
            "5",
            "-o",
            str(output),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file(), result.stdout + result.stderr
    assert len(output.read_text()) < len(source.read_text())
    reduced = subprocess.run([sys.executable, str(output)], capture_output=True, text=True, timeout=10, check=False)
    assert reduced.returncode != 0
    assert failure in reduced.stderr
