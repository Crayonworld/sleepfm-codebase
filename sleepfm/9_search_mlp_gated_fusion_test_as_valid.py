import argparse
import importlib.util
from pathlib import Path


SEARCH_ENGINE_PATH = Path(__file__).resolve().with_name("7_search_mlp_gated_fusion.py")
spec = importlib.util.spec_from_file_location("mlp_gated_fusion_search", SEARCH_ENGINE_PATH)
search_engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search_engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Exploratory MLPGatedFusionHead search that treats the test split as the "
            "validation split for epoch-level checkpointing, early stopping, and "
            "hyperparameter selection. This invalidates test-set unbiasedness."
        )
    )
    parser.add_argument("--dataset_dir", type=str, default=None, help="Path to preprocessed data")
    parser.add_argument("--dataset_file", type=str, default="dataset_events_-1.pickle", help="Event dataset file")
    parser.add_argument("--output_file", type=str, required=True, help="Output directory under dataset_dir or absolute path")
    parser.add_argument("--num_trials", type=int, default=42, help="Initial trial count, including baseline trial 000")
    parser.add_argument("--top_k", type=int, default=4, help="Number of initial configs to refit with extra seeds")
    parser.add_argument("--refit_seeds", type=str, default="43,44", help="Comma-separated extra seeds for top-k refits")
    parser.add_argument("--search_seed", type=int, default=42, help="Seed used for initial sampling and trial 000")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--input_dim", type=int, default=512)
    args = parser.parse_args()
    args.selection_metric = "test_macro_f1"
    args.monitor_split = "test"
    args.search_name = "mlp_gated_test_as_valid_macro_f1_search"
    args.best_checkpoint_name = "mlp_fusion_head_test_as_valid_search_best.pt"
    search_engine.main(args)
