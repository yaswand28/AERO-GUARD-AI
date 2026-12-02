
from pathlib import Path
import yaml
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "data" / "dataset" / "aircraft-skin-defects"
DATA_YAML = DATASET_DIR / "data.yaml"

def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset config missing: {DATA_YAML}")

    with open(DATA_YAML, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    print("Dataset classes:", config.get("names"))
    print("Train path:", config.get("train"))
    print("Validation path:", config.get("val"))

    print("\nStarting YOLO model setup...")
    model = YOLO(str(PROJECT_DIR / "data" / "yolov8n.pt"))

    model.train(
        data=str(DATA_YAML),
        epochs=20,
        imgsz=640,
        batch=4,
        workers=2,
        project=str(PROJECT_DIR / "runs" / "detect"),
        name="aero_guard_experiment",
        exist_ok=True,
    )

    print("\nTraining finished.")
    print("Review the validation metrics before using any predictions.")

if __name__ == "__main__":
    main()
