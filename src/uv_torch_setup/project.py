import os
import re
import subprocess
import tomllib
import warnings
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


class SetupError(RuntimeError):
    """uv could not inspect or update the project."""


class MissingLockWarning(UserWarning):
    """The project has no uv.lock yet."""


@dataclass(frozen=True)
class DetectionResult:
    backend: str
    index_url: str


def _uv(*args: str, cwd: Path, stdin: str | None = None) -> str:
    # A tool installation may have its own active venv. Select the target
    # interpreter and project from the caller's directory in every subprocess.
    env = os.environ.copy()
    for name in ("UV_PROJECT", "UV_WORKING_DIR", "VIRTUAL_ENV"):
        env.pop(name, None)
    try:
        proc = subprocess.run(
            ["uv", *args], cwd=cwd, env=env, input=stdin, capture_output=True,
            encoding="utf-8", errors="replace", check=False,
        )
    except OSError as exc:
        raise SetupError(f"Cannot run uv: {exc}") from exc
    if proc.returncode:
        raise SetupError(proc.stderr.strip() or f"uv {args[0]} exited with {proc.returncode}")
    return proc.stdout.strip()


def _manifest(directory: Path) -> dict:
    path = directory / "pyproject.toml"
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SetupError(f"{path}: {exc}") from exc


def _locked_project(cwd: Path) -> bool:
    for directory in (cwd, *cwd.parents):
        manifest = _manifest(directory)
        settings = manifest.get("tool", {}).get("uv", {})
        if settings.get("managed") is False:
            return False
        if "project" in manifest or "workspace" in settings:
            break
    else:
        return False

    root = Path(_uv("workspace", "dir", cwd=cwd))
    if _manifest(root).get("tool", {}).get("uv", {}).get("managed") is False:
        return False
    if not (root / "uv.lock").is_file():
        warnings.warn(f"No uv.lock in {root}", MissingLockWarning, stacklevel=3)
        return False
    return True


def _requirements(version: str | None, vision: bool, audio: bool) -> list[str]:
    # Only accept one exact version. uv validates the PEP 440 version itself.
    if version is not None and not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z.!+_-]*", version):
        raise SetupError("--torch-version expects a single version, e.g. 2.15.0")
    packages = ["torch" if version is None else f"torch=={version}"]
    if vision:
        packages.append("torchvision")
    if audio:
        packages.append("torchaudio")
    return packages


def _selected_index(compiled: str, package: str) -> DetectionResult:
    # An annotation belongs to the preceding requirement. Other packages
    # (including torch dependencies) can legitimately come from another index.
    selected = False
    for line in compiled.splitlines():
        if line.startswith((" ", "\t")):
            if selected and line.strip().startswith("# from "):
                url = line.strip().removeprefix("# from ").rstrip("/")
                parts = urlsplit(url)
                backend = re.fullmatch(r"/whl/(cpu|cu\d+|xpu|rocm[\d.]+)", parts.path)
                if parts.scheme == "https" and parts.hostname == "download.pytorch.org" and backend:
                    return DetectionResult(backend[1], url)
                raise SetupError(f"Unrecognized {package} index: {url}")
        else:
            selected = line.startswith(f"{package}==")
    raise SetupError(f"uv returned no index annotation for {package}")


def _resolve(cwd: Path, backend: str, requirements: list[str]) -> DetectionResult:
    python = _uv("python", "find", cwd=cwd)
    options = ["--no-deps"] if len(requirements) == 1 else []
    compiled = _uv(
        "pip", "compile", "-", "--python", python, "--no-config", "--no-header",
        "--emit-index-annotation", "--torch-backend", backend, *options,
        cwd=cwd, stdin="\n".join(requirements) + "\n",
    )
    result = _selected_index(compiled, "torch")
    for companion in requirements[1:]:
        if _selected_index(compiled, companion) != result:
            raise SetupError(f"{companion} and torch resolved to different indexes")
    if backend != "auto" and result.backend != backend:
        raise SetupError(f"Requested {backend}, but uv selected {result.backend}")
    return result


def detect(*, torch_backend: str = "auto", torch_version: str | None = None,
           with_torchvision: bool = False, with_torchaudio: bool = False) -> DetectionResult | None:
    """Return the backend and index, or None when the project is ineligible."""
    cwd = Path.cwd()
    if not _locked_project(cwd):
        return None
    requirements = _requirements(torch_version, with_torchvision, with_torchaudio)
    return _resolve(cwd, torch_backend, requirements)


def install(*, torch_backend: str = "auto", torch_version: str | None = None,
            with_torchvision: bool = False, with_torchaudio: bool = False) -> DetectionResult | None:
    """Use uv add in the current directory to update and sync the target project."""
    cwd = Path.cwd()
    if not _locked_project(cwd):
        return None
    requirements = _requirements(torch_version, with_torchvision, with_torchaudio)
    result = _resolve(cwd, torch_backend, requirements)
    _uv("add", "--index", f"pytorch={result.index_url}", *requirements, cwd=cwd)
    return result
