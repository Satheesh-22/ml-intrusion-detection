"""Run cross-dataset generalization evaluation."""
import sys, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from src.evaluation.cross_dataset import run_cross_dataset_evaluation, save_cross_dataset_results, load_config
from src.evaluation.comparison import plot_transfer_matrix_heatmap, plot_cross_dataset_summary

config = load_config()
transfer_matrices, detailed_results = run_cross_dataset_evaluation(config=config)
save_cross_dataset_results(transfer_matrices, detailed_results, config)

# Generate heatmap plots
figures_dir = os.path.join(config["paths"]["figures"], "cross_dataset")
for model_name, matrix in transfer_matrices.items():
    plot_transfer_matrix_heatmap(
        matrix, model_name,
        save_path=os.path.join(figures_dir, f"transfer_matrix_{model_name}.png")
    )
plot_cross_dataset_summary(
    transfer_matrices,
    save_path=os.path.join(figures_dir, "cross_dataset_summary.png")
)
print("\nCross-dataset evaluation complete!")
