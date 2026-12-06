"""Freeze the test-only cohort from the published PAD-UFES-20 metadata."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = "https://doi.org/10.17632/zr7vgbcyr2.1"
METADATA_SHA256 = "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
DIAGNOSES = frozenset({"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"})
FIELDS = ("patient_id", "lesion_id", "img_id", "diagnostic", "biopsed")


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def reserve_cohort(data_dir: Path) -> dict:
    source_path = data_dir / "metadata.csv"
    if sha256(source_path) != METADATA_SHA256:
        raise ValueError("Expected the pinned PAD-UFES-20 v1 metadata.csv")
    with source_path.open(encoding="utf-8-sig", newline="") as source:
        rows = [{field: row[field] for field in FIELDS} for row in csv.DictReader(source)]

    image_ids = {row["img_id"] for row in rows}
    if len(image_ids) != len(rows) or any(
        not all(row.values()) or row["diagnostic"] not in DIAGNOSES or row["biopsed"] not in {"True", "False"} for row in rows
    ):
        raise ValueError("Expected unique image IDs and complete, supported labels")
    lesions: dict[tuple[str, str], tuple[str, str]] = {}
    for row in rows:
        key = (row["patient_id"], row["lesion_id"])
        label = (row["diagnostic"], row["biopsed"])
        if lesions.setdefault(key, label) != label:
            raise ValueError("Inconsistent labels for the same patient and lesion")

    cohort_dir = data_dir / "reserved"
    with TemporaryDirectory(dir=data_dir) as temporary:
        staged = Path(temporary) / "reserved"
        staged.mkdir()
        cohort_path = staged / "cohort.csv"
        with cohort_path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=(*FIELDS, "role"), lineterminator="\n")
            writer.writeheader()
            writer.writerows({**row, "role": "external_test_only"} for row in sorted(rows, key=lambda row: row["img_id"]))
        metadata = {
            "source": SOURCE,
            "role": "external_test_only",
            "source_metadata_sha256": METADATA_SHA256,
            "cohort_sha256": sha256(cohort_path),
            "photos": len(rows),
            "patients": len({row["patient_id"] for row in rows}),
            "patient_lesion_pairs": len(lesions),
            "melanoma_photos": sum(row["diagnostic"] == "MEL" for row in rows),
            "melanoma_patient_lesion_pairs": sum(diagnosis == "MEL" for diagnosis, _ in lesions.values()),
            "biopsy_proven_photos": sum(row["biopsed"] == "True" for row in rows),
        }
        manifest_path = staged / "manifest.json"
        manifest_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if cohort_dir.exists():
            if any(not (cohort_dir / path.name).is_file() or sha256(cohort_dir / path.name) != sha256(path) for path in staged.iterdir()):
                raise ValueError("Existing phone cohort differs from the frozen reservation")
        else:
            staged.rename(cohort_dir)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/external/pad-ufes-20-v1"))
    args = parser.parse_args()
    print(json.dumps(reserve_cohort(args.data_dir), indent=2))
