"""Console entry point of the installed package: 'cofactor ...' and 'python -m cofactor ...'."""
import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
    import cofactor_cli

    return cofactor_cli.main()


if __name__ == "__main__":
    sys.exit(main())
