import argparse
import json

import pandas as pd

from modeling import train_and_evaluate


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a telecom churn model.")
    parser.add_argument("--data", required=True, help="Path to customer churn CSV.")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    metrics, comparison, *_ = train_and_evaluate(df, args.output_dir)
    print(json.dumps(metrics, indent=2))
    print("\nModel comparison:\n", comparison.to_string(index=False))


if __name__ == "__main__":
    main()
