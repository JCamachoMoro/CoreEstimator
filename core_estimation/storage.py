"""Shared CSV output and default locations for reproduction scripts."""

import csv
from pathlib import Path


DATA = Path("data")


def write_csv(path, rows, *, replace=False):
    """Stream result rows to a CSV, retaining the completed rows if a run stops."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if replace else "x", encoding="utf-8", newline="") as output:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            output.flush()
    return path
