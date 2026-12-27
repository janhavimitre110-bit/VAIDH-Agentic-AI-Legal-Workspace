from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR.parent / "VAIDH_Agentic_AI_Data_230"

RESULTS_DIR = BASE_DIR / "results"
TRACES_DIR = BASE_DIR / "traces"
WORKSPACE_DIR = BASE_DIR / "workspace"

# Validate dataset location
if not DATA_DIR.is_dir():
    raise FileNotFoundError(f"Dataset not found: {DATA_DIR}")

if __name__ == "__main__":
    print("Configuration loaded successfully")
    print("Dataset:", DATA_DIR)
    print("Dataset available:", DATA_DIR.exists())