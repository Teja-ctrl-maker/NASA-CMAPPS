"""Fetch the official DS03 member with a bounded, resumable NASA range cache."""
import argparse
import io
import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import requests

from .fetch_ncmapss import URL, RangeReader, extract, fetch, local_entry, read_exact

BLOCK = 32 * 1024**2
PARALLEL = 8
DS03 = "N-CMAPSS_DS03-012.h5"


class CachedRangeReader(RangeReader):
    def __init__(self, root):
        super().__init__()
        if re.fullmatch(r'"[0-9a-f]+(?:-\d+)?"', self.etag) is None:
            raise ValueError("Unexpected NASA archive ETag")
        self.cache = root / f"nasa_ranges_{self.etag.strip(chr(34))}"
        self.cache.mkdir(exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=PARALLEL)
        self.futures = {}

    def block_path(self, offset):
        return self.cache / f"{offset:011d}.bin"

    def retrieve(self, offset):
        end = min(offset + BLOCK, self.size) - 1
        path = self.block_path(offset)
        expected = end - offset + 1
        if path.exists() and path.stat().st_size == expected:
            return path
        temporary = path.with_suffix(".partial")
        for attempt in range(4):
            try:
                with requests.get(
                    URL, headers={"Range": f"bytes={offset}-{end}", "If-Match": self.etag,
                                  "Accept-Encoding": "identity"},
                    stream=True, timeout=(20, 90),
                ) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != (
                        f"bytes {offset}-{end}/{self.size}"
                    ):
                        raise OSError(f"NASA range request returned HTTP {response.status_code}")
                    count = 0
                    with temporary.open("wb") as stream:
                        for data in response.iter_content(1024**2):
                            stream.write(data)
                            count += len(data)
                if count != expected:
                    raise OSError("Partial NASA range response")
                temporary.replace(path)
                return path
            except (requests.RequestException, OSError):
                if attempt == 3:
                    raise

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        pieces = []
        while self.pos < end:
            offset = self.pos // BLOCK * BLOCK
            # Submit the active block first, then a bounded sequential look-ahead.
            for ahead in range(offset, min(self.size, offset + PARALLEL * BLOCK), BLOCK):
                if ahead not in self.futures:
                    self.futures[ahead] = self.executor.submit(self.retrieve, ahead)
            path = self.futures[offset].result()
            take = min(end - self.pos, BLOCK - (self.pos - offset))
            with path.open("rb") as piece:
                piece.seek(self.pos - offset)
                data = piece.read(take)
            if len(data) != take:
                raise OSError("Range cache short read")
            pieces.append(data)
            self.pos += take
            if self.pos // (256 * 1024**2) != (self.pos - take) // (256 * 1024**2):
                print(f"NASA archive stream at {self.pos / 10**9:.2f} GB", flush=True)
        return b"".join(pieces)

    def close(self):
        if hasattr(self, "executor"):
            self.executor.shutdown(wait=True, cancel_futures=True)
        super().close()


# Checkpoint derived from two consecutive byte-aligned stored blocks
# whose payload restores the full 32 KiB deflate history before decoding.
ETAG = '"bc0e65c8560b05cec3f88f964c32c403-918"'
COMPRESSED_CHECKPOINT = 2_930_418_532
DS03_HEADER_FROM_CHECKPOINT = 13_385_030
EXPECTED_CRC = 0x09436AC4


class NestedWindow(io.RawIOBase):
    def __init__(self, remote):
        self.remote = remote
        self.decoder = zlib.decompressobj(-15)
        self.buffer = b""
        self.offset = 0

    def readable(self):
        return True

    def readinto(self, target):
        while self.offset == len(self.buffer):
            source = self.remote.read(2 * 1024**2)
            if not source or self.decoder.eof:
                return 0
            self.buffer = self.decoder.decompress(source)
            self.offset = 0
        count = min(len(target), len(self.buffer) - self.offset)
        target[:count] = self.buffer[self.offset:self.offset + count]
        self.offset += count
        return count


def seek_to_member(root):
    with CachedRangeReader(root) as remote:
        if remote.etag != ETAG:
            raise ValueError("Known ZIP checkpoint does not match the current NASA archive")
        remote.seek(COMPRESSED_CHECKPOINT)
        with io.BufferedReader(NestedWindow(remote), 1024**2) as nested:
            remaining = DS03_HEADER_FROM_CHECKPOINT
            while remaining:
                block = min(remaining, 2 * 1024**2)
                read_exact(nested, block)
                remaining -= block
            name, method, crc, compressed, raw = local_entry(nested)
            if name != f"data_set/{DS03}" or crc != EXPECTED_CRC:
                raise OSError("The decoded ZIP checkpoint did not match the DS03 member header")
            print(f"Found official DS03 member at the checkpoint: {compressed:,} compressed bytes.", flush=True)
            destination = root / DS03
            sha = extract(nested, destination, method, crc, compressed, raw)
            destination.with_suffix(".json").write_text(json.dumps({
                "source": URL, "archive_etag": remote.etag, "member": name,
                "bytes": raw, "crc32": f"{crc:08x}", "sha256": sha,
                "compressed_checkpoint": COMPRESSED_CHECKPOINT,
            }, indent=2), encoding="utf-8")
            print("Verified the official DS03 ZIP-member CRC and saved its SHA-256.", flush=True)
        return remote.cache


def main(root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / DS03
    if target.exists() and target.with_suffix(".json").exists():
        print("The verified DS03 file is already present.")
        return
    cache = None
    try:
        cache = seek_to_member(root)
    except (OSError, ValueError, zlib.error) as error:
        print(f"ZIP checkpoint requires sequential fallback: {error}", flush=True)

        def factory():
            nonlocal cache
            reader = CachedRangeReader(root)
            cache = reader.cache
            return reader

        fetch(root, [DS03], reader_factory=factory)
    if cache is not None:
        # Delete only the block files produced by this downloader after CRC validation.
        for path in cache.iterdir():
            if path.is_file() and re.fullmatch(r"\d{11}\.(bin|partial)", path.name):
                path.unlink()
        if not any(cache.iterdir()):
            cache.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
