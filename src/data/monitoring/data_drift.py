
from pathlib import Path
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

# Project monitoring directory
BASE_DIR = Path(__file__).parent

# Load datasets
reference_data = pd.read_csv(BASE_DIR / "reference_data.csv")
current_data = pd.read_csv(BASE_DIR / "current_data.csv")

# Exclude target column from feature drift monitoring
reference_data = reference_data.drop(columns=["Churn"], errors="ignore")
current_data = current_data.drop(columns=["Churn"], errors="ignore")

# Check that both datasets have matching columns
if set(reference_data.columns) != set(current_data.columns):
    raise ValueError("Reference and current datasets have different columns!")

current_data = current_data[reference_data.columns]

# Create Evidently drift report
report = Report([
    DataDriftPreset()
])

# Compare reference and current data
result = report.run(
    reference_data=reference_data,
    current_data=current_data
)

# Save HTML report
report_path = BASE_DIR / "data_drift_report.html"
result.save_html(str(report_path))

print("Data drift monitoring completed!")
print(f"Report saved at: {report_path}")
