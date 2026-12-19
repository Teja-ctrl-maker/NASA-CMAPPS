"""Resume the interrupted DS02 extraction using a revision-pinned HDF5 mirror."""
import hashlib
import json
import re
from pathlib import Path

import requests

from .fetch_ncmapss import URL as NASA_ARCHIVE

REPO = "NovaBenya/N-CMAPSS_DS02-006.h5"
MEMBER = "N-CMAPSS_DS02-006.h5"
EXPECTED_BYTES = 2450472504
EXPECTED_SHA256 = "47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765"
DIRECTORY = Path(__file__).resolve().parent / "runs" / "ncmapss_validation" / "source"
MIB = 1024**2


def request_part(session, url, start, stop):
    response = session.get(
        url, headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
        stream=True, timeout=(20, 60),
    )
    expected = f"bytes {start}-{stop}/{EXPECTED_BYTES}"
    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
        response.close()
        raise OSError(f"Mirror did not return the requested range (HTTP {response.status_code})")
    return response


def resume():
    final = DIRECTORY / MEMBER
    partial = final.with_suffix(".partial")
    manifest = final.with_suffix(".json")
    if final.exists() and manifest.exists():
        return
    if final.exists() or not partial.is_file():
        raise FileNotFoundError("Expected the interrupted DS02 partial and no completed file")
    with requests.Session() as session:
        r = session.get(f"https://huggingface.co/api/datasets/{REPO}", timeout=20)
        r.raise_for_status()
        revision = r.json()["sha"]
        if not re.fullmatch("[a-f0-9]{40}", revision):
            raise ValueError("Unexpected Hugging Face revision format")
        tree = session.get(f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}", timeout=20)
        tree.raise_for_status()
        entry, = [item for item in tree.json() if item["path"] == MEMBER]
        if (entry["size"], entry["lfs"]["oid"]) != (EXPECTED_BYTES, EXPECTED_SHA256):
            raise ValueError("Mirror revision does not have the expected size and SHA-256")
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{MEMBER}"
        offset = partial.stat().st_size
        if not 65536 <= offset <= EXPECTED_BYTES:
            raise ValueError("Unexpected partial-file size")
        for start in (0, offset // 2, offset - 65536):
            with request_part(session, url, start, start + 65535) as response, partial.open("rb") as local:
                local.seek(start)
                if response.content != local.read(65536):
                    raise ValueError(f"The mirror and the NASA-extracted prefix differ at byte {start}")
        print(f"Verified the NASA prefix against the mirror; resuming at {offset:,} bytes", flush=True)
        attempts = 0
        while (offset := partial.stat().st_size) < EXPECTED_BYTES:
            try:
                with request_part(session, url, offset, EXPECTED_BYTES - 1) as response, partial.open("ab") as target:
                    for chunk in response.iter_content(MIB):
                        target.write(chunk)
                        end = offset + len(chunk)
                        if end // (128 * MIB) != offset // (128 * MIB):
                            print(f"DS02: {end / MIB:.0f}/{EXPECTED_BYTES / MIB:.0f} MiB", flush=True)
                        offset = end
                if offset != EXPECTED_BYTES:
                    raise OSError("Mirror stream finished early")
            except (requests.RequestException, OSError):
                attempts += 1
                if attempts >= 4 or partial.stat().st_size > EXPECTED_BYTES:
                    raise
                print(f"Retrying from byte {partial.stat().st_size:,}", flush=True)
        with partial.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != EXPECTED_SHA256:
            raise ValueError("The completed file differs from the mirror SHA-256")
        partial.replace(final)
        manifest.write_text(json.dumps({
            "source": NASA_ARCHIVE, "resume_mirror": url, "member": f"data_set/{MEMBER}",
            "bytes": EXPECTED_BYTES, "sha256": actual,
            "verification": "NASA prefix matched at sampled offsets; full file matched revision-pinned mirror SHA-256",
        }, indent=2), encoding="utf-8")
        print("Verified the complete DS02 HDF5 SHA-256.", flush=True)


if __name__ == "__main__":
    resume()
