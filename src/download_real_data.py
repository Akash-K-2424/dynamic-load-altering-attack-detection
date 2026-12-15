"""Download the public StoreNet household power, energy, and weather records.

The source collection is CC0 and contains one-minute 2020 traces for 20 homes.
The matching energy records are retained alongside the power measurements for
reproducibility and future checks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "storenet"
COLLECTION_ID = 6829134
COLLECTION_API = (
    f"https://api.figshare.com/v2/collections/{COLLECTION_ID}/articles"
    "?page=1&page_size=100"
)


def curl_bytes(url: str) -> bytes:
    result = subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2", url],
        check=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_records() -> list[dict]:
    summary = json.loads(curl_bytes(COLLECTION_API))
    records = []
    for item in summary:
        title = item["title"]
        if re.fullmatch(r"H(?:[1-9]|1[0-9]|20)_W", title):
            folder = "power"
        elif re.fullmatch(r"H(?:[1-9]|1[0-9]|20)_Wh", title):
            folder = "energy"
        elif title == "Weather data":
            folder = "weather"
        elif title in {"Read me", "data processing"}:
            folder = "source"
        else:
            continue

        detail = json.loads(curl_bytes(item["url"]))
        for file_info in detail.get("files", []):
            records.append({
                "title": title,
                "article_id": item["id"],
                "doi": detail.get("doi"),
                "license": detail.get("license", {}).get("name"),
                "folder": folder,
                **file_info,
            })
    return records


def download_record(record: dict) -> dict:
    destination_dir = RAW / record["folder"]
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / record["name"]
    expected_size = int(record["size"])
    expected_md5 = record["supplied_md5"]

    if destination.exists() and destination.stat().st_size == expected_size:
        if md5_file(destination) == expected_md5:
            return {"title": record["title"], "path": str(destination.relative_to(ROOT)), "status": "verified-existing"}

    with tempfile.NamedTemporaryFile(
        prefix=destination.name + ".", suffix=".part", dir=destination_dir, delete=False
    ) as temporary:
        temp_path = Path(temporary.name)

    try:
        subprocess.run(
            [
                "curl", "--fail", "--location", "--silent", "--show-error",
                "--retry", "2", "--max-time", "300", "--output", str(temp_path),
                record["download_url"],
            ],
            check=True,
        )
        if temp_path.stat().st_size != expected_size:
            raise ValueError(f"{record['name']}: expected {expected_size} bytes, got {temp_path.stat().st_size}")
        observed_md5 = md5_file(temp_path)
        if observed_md5 != expected_md5:
            raise ValueError(f"{record['name']}: checksum mismatch ({observed_md5})")
        temp_path.replace(destination)
        return {"title": record["title"], "path": str(destination.relative_to(ROOT)), "status": "downloaded"}
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    records = selected_records()
    expected_power = {f"H{i}_W" for i in range(1, 21)}
    expected_energy = {f"H{i}_Wh" for i in range(1, 21)}
    actual_power = {record["title"] for record in records if record["folder"] == "power"}
    actual_energy = {record["title"] for record in records if record["folder"] == "energy"}
    if actual_power != expected_power:
        missing = sorted(expected_power - actual_power)
        raise RuntimeError(f"Collection did not return all 20 power records; missing {missing}")
    if actual_energy != expected_energy:
        missing = sorted(expected_energy - actual_energy)
        raise RuntimeError(f"Collection did not return all 20 energy records; missing {missing}")
    if not any(record["folder"] == "weather" for record in records):
        raise RuntimeError("Collection did not return the weather record")

    outcomes = []
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download_record, record): record for record in records}
        for future in as_completed(futures):
            record = futures[future]
            try:
                outcome = future.result()
                outcomes.append(outcome)
                print(f"{outcome['status']}: {outcome['title']}", flush=True)
            except Exception as error:  # Keep completed files and report each failed record.
                errors.append({"title": record["title"], "error": str(error)})
                print(f"failed: {record['title']}: {error}", flush=True)

    manifest = {
        "source": "StoreNet Irish Energy Community dataset, Figshare collection",
        "collection_id": COLLECTION_ID,
        "collection_doi": f"10.6084/m9.figshare.c.{COLLECTION_ID}.v1",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "license": "CC0",
        "records": outcomes,
        "errors": errors,
    }
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if errors:
        raise SystemExit(f"Downloaded {len(outcomes)}/{len(records)} records; see {RAW / 'manifest.json'}")
    print(f"Downloaded and verified {len(outcomes)} records. Manifest: {RAW / 'manifest.json'}")


if __name__ == "__main__":
    main()
