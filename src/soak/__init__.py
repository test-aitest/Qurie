import sys


def main() -> None:
    from soak.cli import main as run

    sys.exit(run())
