"""Build a read-only API snapshot from the exact ZIP used for training."""

import argparse
import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd

from transactions import Transaction


def restore(source, root):
    manifest = json.loads((root / "metrics.json").read_text())
    if manifest["fraction"] != 1:
        raise ValueError("Only full runs can be restored.")
    destination = root / "history.db"
    if destination.exists():
        raise FileExistsError(destination)
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
            raise ValueError("Use the original training archive.")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "history.db"
        db = sqlite3.connect(path)
        try:
            for chunk in pd.read_csv(
                source, usecols=list(Transaction.model_fields), chunksize=100000
            ):
                chunk.to_sql(
                    "events", db, if_exists="append", index_label="id", chunksize=10000
                )
            for col in ("nameDest", "nameOrig"):
                db.execute(f"CREATE INDEX {col} ON events({col},step)")
            if db.execute("SELECT count(*) FROM events").fetchone()[0] != sum(
                p["rows"] for p in manifest["windows"]
            ):
                raise ValueError("History size mismatch")
            db.commit()
        finally:
            db.close()
        path.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    restore(**vars(parser.parse_args()))
