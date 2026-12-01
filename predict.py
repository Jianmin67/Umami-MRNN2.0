"""Command-line entry point for the Umami-MRNN2.0 PepFusion-PFN release."""
import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Predict umami-class probabilities for a peptide CSV.")
    parser.add_argument("--input", type=Path, required=True, help="CSV with a sequence column")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"), help="output CSV file")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--infer-all", action="store_true", help="recompute all rows with the full training fit")
    parser.add_argument("--threshold", choices=("policy", "fixed"), default="policy", help="release policy or fixed 0.50")
    args = parser.parse_args()
    # Resolve user paths first. TabPFN 9.2 reads the released fit's relative checkpoint path from the cwd.
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    if args.input == args.output:
        parser.error("choose a different output file to preserve the input")
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    os.chdir(root)
    try:
        from umami_mrnn2.predictor import predict
        predict(args)
    except (ValueError, FileNotFoundError, ModuleNotFoundError) as exc:
        parser.exit(2, f"Prediction error: {exc}\n")


if __name__ == "__main__":
    main()
