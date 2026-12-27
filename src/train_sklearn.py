"""Train the Phase 2 scikit-learn model from the repository root."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.phase2_model import train_model

if __name__ == "__main__":
    result = train_model()
    print("Training completed.")
    print(
        f"Rows: {result['dataset_rows']} | Accuracy: {result['accuracy']}% | "
        f"Weighted F1: {result['weighted_f1']}%"
    )
    print("Saved model: models/crop_sklearn_pipeline.joblib")
    print("Saved metrics: database/sklearn_metrics.json")
