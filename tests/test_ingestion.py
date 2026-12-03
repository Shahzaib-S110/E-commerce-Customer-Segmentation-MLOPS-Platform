import zipfile

import pandas as pd
import pytest

from src.data import ingest


def test_missing_zip_file_raises_error(tmp_path, monkeypatch):

    monkeypatch.setattr(ingest, "ZIP_FILE", tmp_path / "missing.zip")

    with pytest.raises(FileNotFoundError):
        ingest.extract_and_convert()


def test_zip_without_excel_raises_error(tmp_path, monkeypatch):

    zip_path = tmp_path / "data.zip"

    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("readme.txt", "No Excel file")

    monkeypatch.setattr(ingest, "ZIP_FILE", zip_path)
    monkeypatch.setattr(ingest, "EXTRACT_DIR", tmp_path / "extracted")

    with pytest.raises(FileNotFoundError, match="No Excel file"):
        ingest.extract_and_convert()


def test_successful_extraction(tmp_path, monkeypatch):

    source_excel = tmp_path / "retail.xlsx"

    sample = pd.DataFrame({
        "InvoiceNo": ["10001"],
        "Quantity": [2],
        "UnitPrice": [10.0],
    })

    sample.to_excel(source_excel, index=False)

    zip_path = tmp_path / "data.zip"

    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.write(source_excel, arcname="retail.xlsx")

    output_path = tmp_path / "online_retail.csv"

    monkeypatch.setattr(ingest, "ZIP_FILE", zip_path)
    monkeypatch.setattr(ingest, "EXTRACT_DIR", tmp_path / "extracted")
    monkeypatch.setattr(ingest, "OUTPUT_CSV", output_path)

    ingest.extract_and_convert()

    assert output_path.exists()

    result = pd.read_csv(output_path)

    assert len(result) == 1
    assert result.loc[0, "InvoiceNo"] == 10001
