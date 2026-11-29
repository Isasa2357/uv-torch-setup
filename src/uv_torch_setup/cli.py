import argparse
import sys
import warnings

from .project import MissingLockWarning, SetupError, detect, install


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="uv-torch-setup", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, summary in (("detect", "Print the selected backend and index URL."),
                             ("install", "Add PyTorch to the current uv project.")):
        sub = commands.add_parser(command, help=summary, allow_abbrev=False)
        sub.add_argument("--torch-backend", default="auto", help="auto, cpu, or a uv PyTorch backend")
        sub.add_argument("--torch-version", help="exact PyTorch version (default: uv add behavior)")
        sub.add_argument("--with-torchvision", action="store_true")
        sub.add_argument("--with-torchaudio", action="store_true")
    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MissingLockWarning)
            result = (detect if command == "detect" else install)(**options)
    except MissingLockWarning as warning:
        print(f"warning: {warning}", file=sys.stderr)
        return 0
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if result is not None and command == "detect":
        print(f"backend={result.backend}\nindex url={result.index_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
