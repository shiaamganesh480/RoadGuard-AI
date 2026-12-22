
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

# Project root
ROOT = Path(__file__).resolve().parents[2]

# Evaluation results
results = {
    "Baseline": {
        "precision": 0.44045966,
        "recall": 0.334164,
        "mAP50": 0.325274,
        "mAP50-95": 0.139539,
    },
    "Augmented": {
        "precision": 0.447,
        "recall": 0.306,
        "mAP50": 0.325,
        "mAP50-95": 0.139,
    },
}

class_results = {
    "longitudinal_crack": {"Baseline": 0.237, "Augmented": 0.225},
    "transverse_crack": {"Baseline": 0.101, "Augmented": 0.112},
    "alligator_crack": {"Baseline": 0.578, "Augmented": 0.582},
    "pothole": {"Baseline": 0.385, "Augmented": 0.380},
}

output_dir = ROOT / "runs" / "analysis" / "model_comparison"
output_dir.mkdir(parents=True, exist_ok=True)

# Overall metrics
df = pd.DataFrame(results).T
df.to_csv(output_dir / "overall_comparison.csv")

with open(output_dir / "comparison_results.json", "w") as f:
    json.dump(
        {"overall": results, "class_wise_mAP50": class_results},
        f,
        indent=4
    )

# Overall comparison graph
ax = df.plot(kind="bar", figsize=(11, 6))
ax.set_title("Baseline vs Augmented YOLO11n")
ax.set_ylabel("Metric score")
ax.set_ylim(0, 1)
ax.set_xlabel("Model")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(output_dir / "overall_comparison.png", dpi=300)
plt.close()

# Class-wise comparison graph
class_df = pd.DataFrame(class_results).T
ax = class_df.plot(kind="bar", figsize=(11, 6))
ax.set_title("Class-wise mAP50 Comparison")
ax.set_ylabel("mAP50")
ax.set_ylim(0, 1)
ax.set_xlabel("Damage class")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(output_dir / "class_wise_comparison.png", dpi=300)
plt.close()

print("MODEL COMPARISON COMPLETED")
print(df.round(4))
print("\nCLASS-WISE mAP50")
print(class_df.round(4))
print(f"\nReports saved to: {output_dir}")
