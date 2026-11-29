import contextlib
import io
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from uv_torch_setup import DetectionResult, MissingLockWarning, SetupError, detect, install
from uv_torch_setup.cli import main
from uv_torch_setup.project import _selected_index


class ProjectTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.enterContext(contextlib.chdir(self.root))
        self.enterContext(patch.dict(os.environ, {
            "UV_CACHE_DIR": str(self.root / "cache"), "UV_PYTHON": sys.executable,
            "UV_OFFLINE": "1", "UV_PYTHON_DOWNLOADS": "never",
        }))

    def manifest(self, folder, name):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "pyproject.toml").write_text(
            f'[project]\nname="{name}"\nversion="0.1.0"\nrequires-python=">=3.11"\n',
            encoding="utf-8",
        )

    def test_unmanaged_and_missing_lock(self):
        self.assertIsNone(detect())
        self.manifest(self.root, "demo")
        with self.assertWarns(MissingLockWarning):
            self.assertIsNone(install())
        self.assertFalse(Path("uv.lock").exists())
        self.assertFalse(Path(".venv").exists())
        with Path("pyproject.toml").open("a", encoding="utf-8") as stream:
            stream.write("[tool.uv]\nmanaged=false\n")
        Path("uv.lock").touch()
        self.assertIsNone(install())

    def test_nested_cli_output_and_exact_requirement(self):
        self.manifest(self.root, "demo")
        Path("uv.lock").touch()
        Path("src").mkdir()
        stdout = io.StringIO()
        result = DetectionResult("cu132", "https://download.pytorch.org/whl/cu132")
        with contextlib.chdir("src"), patch(
            "uv_torch_setup.project._resolve", return_value=result,
        ) as resolve, patch.object(sys, "argv", [
            "uv-torch-setup", "detect", "--torch-version", "2.15.0", "--with-torchaudio",
        ]), contextlib.redirect_stdout(stdout):
            self.assertEqual(main(), 0)
        self.assertEqual(stdout.getvalue(), f"backend=cu132\nindex url={result.index_url}\n")
        self.assertEqual(resolve.call_args.args[1:], ("auto", ["torch==2.15.0", "torchaudio"]))

    def test_annotation_only_for_requested_package(self):
        text = ("sympy==1.0\n    # from https://pypi.org/simple\n"
                "torch==2.15.0+cu132\n    # via torchvision\n"
                "    # from https://download.pytorch.org/whl/cu132\n")
        self.assertEqual(_selected_index(text, "torch").backend, "cu132")
        with self.assertRaises(SetupError):
            _selected_index(text, "torchvision")

    def test_install_into_workspace_member_using_real_uv(self):
        self.manifest(self.root, "root-project")
        with Path("pyproject.toml").open("a", encoding="utf-8") as stream:
            stream.write('[tool.uv.workspace]\nmembers=["packages/*"]\n')
        member = self.root / "packages/demo"
        self.manifest(member, "demo")
        subprocess.run(["uv", "lock"], check=True, capture_output=True)
        root_manifest = Path("pyproject.toml").read_bytes()
        for backend in ("cpu", "cu132"):
            index = self.root / "indexes" / backend
            package = index / "torch"
            package.mkdir(parents=True)
            version = f"1.0+{backend}"
            wheel = package / f"torch-{version}-py3-none-any.whl"
            dist = f"torch-{version}.dist-info"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("torch/__init__.py", f"__version__ = '{version}'\n")
                archive.writestr(f"{dist}/METADATA", f"Metadata-Version: 2.1\nName: torch\nVersion: {version}\n")
                archive.writestr(f"{dist}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
                archive.writestr(f"{dist}/RECORD", "")
            (package / "index.html").write_text(f'<a href="{wheel.name}">{wheel.name}</a>')
            result = DetectionResult(backend, index.as_uri())
            nested = member / "src"
            nested.mkdir(exist_ok=True)
            with contextlib.chdir(nested), patch("uv_torch_setup.project._resolve", return_value=result):
                self.assertEqual(install(torch_version="1.0"), result)
            self.assertEqual(Path("pyproject.toml").read_bytes(), root_manifest)
            metadata = tomllib.loads((member / "pyproject.toml").read_text())
            self.assertEqual(metadata["project"]["dependencies"], ["torch==1.0"])
            self.assertIn(metadata["tool"]["uv"]["index"][0]["url"].rstrip("/"),
                          (index.as_uri(), index.as_posix()))
            locked = tomllib.loads(Path("uv.lock").read_text())
            self.assertEqual(next(p["version"] for p in locked["package"] if p["name"] == "torch"), version)
            python = Path(".venv") / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            installed = subprocess.check_output([python, "-c", "import torch; print(torch.__version__)"], text=True)
            self.assertEqual(installed.strip(), version)
