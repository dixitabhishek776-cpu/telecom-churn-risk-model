import argparse
import joblib
import pandas as pd
from src.data import normalize_target, clean_features
from src.features import engineer_features
from src.explainability import create_shap_explanations


def main():
    parser = argparse.ArgumentParser(description='Generate optional SHAP explanations.')
    parser.add_argument('--data', required=True, help='Same labelled CSV used for training.')
    parser.add_argument('--model', default='artifacts/best_model.joblib')
    parser.add_argument('--output-dir', default='artifacts')
    args = parser.parse_args()
    raw = pd.read_csv(args.data)
    X, _, _ = normalize_target(raw)
    X = engineer_features(clean_features(X))
    saved = joblib.load(args.model)
    importance = create_shap_explanations(saved['pipeline'], X, args.output_dir)
    print(importance.head(20).to_string(index=False))


if __name__ == '__main__':
    main()
