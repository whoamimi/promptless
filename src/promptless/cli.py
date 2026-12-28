"""
    cli.py
"""

import argparse

from .model import Ember, add_new_ember, list_embers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="promptless", description="Promptless - Prompt Chain Replacement Tool")
    commands = parser.add_subparsers(title="Subcommands", dest="command", required=True)

    add = commands.add_parser("add", help="Add new agent")
    add.add_argument("--name", required=True, help="Name of the agent")
    add.add_argument("--target", nargs="+", required=True, help="List of target phrases")
    add.add_argument("--contrast", nargs="+", required=True, help="List of contrasting phrases")

    commands.add_parser("view", help="View all current agents")

    load = commands.add_parser("load", help="Load an agent and run it on a message")
    load.add_argument("--name", default="StopButton", help="Name of the agent")
    load.add_argument("--action", choices=["predict", "predict_proba"], default="predict")
    load.add_argument("--inputs", required=True, help="Message to check")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "add":
            add_new_ember(args.name, args.target, args.contrast)
        elif args.command == "view":
            for idx, name in enumerate(list_embers(), start=1):
                print(f"{idx}. {name}")
        else:
            print(getattr(Ember.load(args.name), args.action)(args.inputs))
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        raise SystemExit(f"promptless: {error}")
