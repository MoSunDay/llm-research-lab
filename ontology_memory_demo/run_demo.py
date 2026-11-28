"""One command: short/full training, checkpointing, evaluation, and report."""

import argparse

from evaluate import run_evaluation
from train import train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/demo")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dense-queries", type=int, default=None,
                        help="Override full and no-memory query counts")
    parser.add_argument("--oracle-queries", type=int, default=None)
    parser.add_argument("--counterfactual-trials", type=int, default=None)
    args = parser.parse_args()
    checkpoint = train_model(
        args.output_dir, args.device, args.smoke, args.steps, args.seed
    )
    results = run_evaluation(
        checkpoint, args.output_dir, args.device, args.smoke,
        dense_queries=args.dense_queries,
        oracle_queries=args.oracle_queries,
        counterfactual_trials=args.counterfactual_trials,
    )
    print("checkpoint:", checkpoint)
    print("full answer accuracy:", results["full"]["answer_accuracy"])
    print("report:", args.output_dir + "/REPORT.md")


if __name__ == "__main__":
    main()
