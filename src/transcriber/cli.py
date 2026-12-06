"""`transcriber` command: installation and diagnostics."""

import argparse

from . import __version__
from .util import utf8_console


def main(argv=None):
    utf8_console()
    p = argparse.ArgumentParser(
        prog="transcriber",
        description="Transcribe recordings and tell who is speaking. "
                    "To transcribe: transcribe-speakers (with speakers) or transcribe (text only).",
    )
    p.add_argument("--version", action="version", version=f"transcriber {__version__}")
    sub = p.add_subparsers(dest="command", metavar="{setup,doctor}")

    s = sub.add_parser(
        "setup", help="Create the two environments (Whisper and pyannote) for this hardware",
    )
    s.add_argument("--cpu", action="store_true",
                   help="Do not install GPU support even if there is an NVIDIA card")
    s.add_argument("--force", action="store_true",
                   help="Rebuild the environments even if they exist (or the v0.1 ones do)")
    s.add_argument("--torch-backend", metavar="BACKEND",
                   help="torch build for diarization: auto, cu128, cu130, cpu... "
                        "(default: auto on Windows with NVIDIA)")

    sub.add_parser("doctor", help="Check the installation and say what is missing")

    args = p.parse_args(argv)
    if args.command == "setup":
        from . import envs
        return envs.main(args)
    if args.command == "doctor":
        from . import doctor
        return doctor.main(args)
    p.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
