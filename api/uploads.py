"""Read the multipart spool directly in a FastAPI worker thread."""

import os
from pathlib import PureWindowsPath

import polars as pl
from fastapi import HTTPException, UploadFile

MAX_UPLOAD_BYTES = int(os.getenv("DATACHEF_MAX_UPLOAD_BYTES", 200 * 1024 * 1024))


def parse_upload(file: UploadFile) -> tuple[pl.DataFrame, str]:
    name = PureWindowsPath(file.filename or "dataset.csv").name
    ext = PureWindowsPath(name).suffix.lower()
    if ext not in {".csv", ".parquet"}:
        raise HTTPException(400, "Only .csv and .parquet files are supported.")
    # Measure the actual spool, independent of the client's Content-Length.
    stream = file.file
    size = stream.seek(0, 2)
    stream.seek(0)
    if size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_BYTES} bytes.")
    if not size:
        raise HTTPException(400, "Uploaded file is empty.")
    try:
        df = (
            pl.read_csv(stream, infer_schema_length=10000, try_parse_dates=True)
            if ext == ".csv"
            else pl.read_parquet(stream)
        )
    except (pl.exceptions.PolarsError, ValueError, OSError, TypeError) as exc:
        raise HTTPException(400, "Unable to parse dataset. Check the file format.") from exc
    if not df.height:
        raise HTTPException(400, "Dataset contains zero rows.")
    return df, name
