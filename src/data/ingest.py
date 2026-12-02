import logging
import zipfile
from pathlib import Path

import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
EXTRACT_DIR = RAW_DATA_DIR / "extracted"
OUTPUT_CSV = RAW_DATA_DIR / "online_retail.csv"

ZIP_FILE = RAW_DATA_DIR / "data.zip"


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def extract_and_convert():

    # Check ZIP file
    if not ZIP_FILE.exists():
        raise FileNotFoundError(f"ZIP file not found: {ZIP_FILE}")

    # Create extraction directory
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Extracting data.zip...")

    # Extract ZIP contents
    with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
        excel_files = [
            name for name in zip_ref.namelist()
            if name.lower().endswith((".xlsx", ".xls"))
        ]

        if not excel_files:
            raise FileNotFoundError("No Excel file found inside data.zip")

        # Extract the Excel file
        excel_filename = excel_files[0]
        zip_ref.extract(excel_filename, EXTRACT_DIR)

    extracted_file = EXTRACT_DIR / excel_filename

    logger.info("Reading Excel dataset...")

    # Read Excel file
    df = pd.read_excel(extracted_file)

    logger.info("Dataset shape: %s", df.shape)

    # Save as CSV
    df.to_csv(OUTPUT_CSV, index=False)

    logger.info("CSV saved successfully: %s", OUTPUT_CSV)


if __name__ == "__main__":
    extract_and_convert()