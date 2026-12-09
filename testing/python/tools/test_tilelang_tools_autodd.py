import os
import subprocess
import sys
import venv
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


def test_autodd_subproc_preserves_virtual_environment(tmp_path):
    repo_root = Path(__file__).resolve().parents[3]
    environment = tmp_path / "venv with spaces"
    builder = venv.EnvBuilder(with_pip=False)
    builder.create(environment)
    interpreter = builder.ensure_directories(environment).env_exe
    package_dir = subprocess.check_output([interpreter, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
    failure = "autodd virtual environment preserved"
    (Path(package_dir) / "_autodd_venv_target.py").write_text(f"def fail():\n    raise RuntimeError({failure!r})\n", encoding="utf-8")
    source = tmp_path / "source.py"
    output = tmp_path / "reduced.py"
    source.write_text("import _autodd_venv_target\nunused_padding = list(range(20))\n_autodd_venv_target.fail()\n", encoding="utf-8")
    original = subprocess.run([interpreter, str(source)], capture_output=True, text=True, timeout=10, check=False)
    assert original.returncode != 0
    assert failure in original.stderr

    # Invoke the virtual environment directly without activating it in PATH.
    # Share AutoDD's installed dependencies, but not the venv-only target module.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run(
        [
            interpreter,
            str(repo_root / "tilelang" / "autodd.py"),
            str(source),
            "--backend",
            "subproc",
            "--err-msg",
            failure,
            "--timeout",
            "5",
            "-o",
            str(output),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file(), result.stdout + result.stderr
    assert len(output.read_text()) < len(source.read_text())
    reduced = subprocess.run([interpreter, str(output)], capture_output=True, text=True, timeout=10, check=False)
    assert reduced.returncode != 0
    assert failure in reduced.stderr
