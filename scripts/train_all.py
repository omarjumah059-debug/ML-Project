import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from claims_ml.data import load_data
from claims_ml.evaluation import best_model, comparison_table
from claims_ml.models import MODEL_NAMES
from claims_ml.persistence import save_model
from claims_ml.training import train_model

df = load_data()
models = {}
for name in MODEL_NAMES:
    models[name] = train_model(name, df)
    save_model(models[name])
    print(name, "saved")

print(comparison_table(models).to_string(index=False))
print("Best model:", best_model(models))
