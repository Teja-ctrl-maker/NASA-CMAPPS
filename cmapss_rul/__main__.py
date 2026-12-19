"""Train, evaluate, or use C-MAPSS remaining useful life models."""
import argparse
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from .data import DEFAULT_DATA, SUBSETS, read_histories
from .evaluation import evaluate, load_bundle, predict
from .training import DEFAULT_RUN, run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate", "predict"):
        sub = commands.add_parser(command)
        sub.add_argument("--run", type=Path, default=DEFAULT_RUN)
        if command != "predict":
            sub.add_argument("--data", type=Path, default=DEFAULT_DATA)
        if command == "train":
            sub.add_argument("--subset", choices=SUBSETS, action="append")
        if command == "predict":
            sub.add_argument("--subset", choices=SUBSETS, required=True)
            sub.add_argument("--input", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        run_training(args.data, args.run, args.subset or SUBSETS)
        return
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.command == "evaluate":
            evaluate(args.data, args.run)
        else:
            bundle, _ = load_bundle(args.run, args.subset)
            frame = read_histories(args.input)
            results, _ = predict(bundle, frame)
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                results.to_csv(stream, index=False)
            print(f"Wrote {len(results)} engine predictions to {args.output}")


if __name__ == "__main__":
    main()
