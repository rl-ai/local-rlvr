"""python -m dm env {from-git,check,score,run} ..."""
import argparse
import sys

from dm import env


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dm")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND")
    env.register(sub)
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 2
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
