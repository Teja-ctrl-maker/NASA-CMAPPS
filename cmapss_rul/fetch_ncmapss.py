"""Extract specified HDF5 members directly from the NASA ZIP using range reads."""
import argparse
import hashlib
import io
import json
import struct
import zlib
from pathlib import Path
from zipfile import ZipFile

import requests

URL = "https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip"
BLOCK = 16 * 1024 * 1024
FILES = ("N-CMAPSS_DS02-006.h5", "N-CMAPSS_DS03-012.h5")


class RangeReader(io.RawIOBase):
    def __init__(self):
        self.session = requests.Session()
        with self.session.head(URL, timeout=30) as head:
            head.raise_for_status()
            self.size = int(head.headers["Content-Length"])
            self.etag = head.headers["ETag"]
        self.pos = self.start = 0
        self.buffer = b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        base = (0, self.pos, self.size)[whence]
        self.pos = base + offset
        if self.pos < 0:
            raise ValueError("negative offset")
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        pieces = []
        while self.pos < end:
            offset = self.pos - self.start
            if not 0 <= offset < len(self.buffer):
                last = min(self.pos + BLOCK, self.size) - 1
                for attempt in range(3):
                    try:
                        with self.session.get(
                            URL, headers={"Range": f"bytes={self.pos}-{last}", "If-Match": self.etag},
                            stream=True, timeout=(20, 90),
                        ) as response:
                            if response.status_code != 206 or response.headers.get("Content-Range") != (
                                f"bytes {self.pos}-{last}/{self.size}"
                            ):
                                raise RuntimeError("NASA server did not return the requested ZIP part")
                            self.buffer = response.content
                            if len(self.buffer) != last - self.pos + 1:
                                raise OSError("Incomplete ZIP block")
                        break
                    except (requests.RequestException, OSError):
                        if attempt == 2:
                            raise
                self.start, offset = self.pos, 0
            take = min(end - self.pos, len(self.buffer) - offset)
            pieces.append(self.buffer[offset:offset + take])
            self.pos += take
        return b"".join(pieces)

    def close(self):
        self.session.close()
        super().close()


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise OSError("Truncated nested ZIP")
    return data


def local_entry(stream):
    head = read_exact(stream, 30)
    signature, _, flags, method, _, _, crc, comp, raw, n, e = struct.unpack("<IHHHHHIIIHH", head)
    if signature != 0x04034B50:
        raise OSError("Requested members missing or invalid nested ZIP signature")
    if flags & 9 or method not in {0, 8}:
        raise OSError("Unsupported nested ZIP member flags or method")
    name = read_exact(stream, n).decode("utf-8")
    extra = read_exact(stream, e)
    if 0xFFFFFFFF in {raw, comp}:
        while extra:
            field, length = struct.unpack_from("<HH", extra)
            if field == 1:
                raw, offset = (struct.unpack_from("<Q", extra, 4)[0], 12) if raw == 0xFFFFFFFF else (raw, 4)
                if comp == 0xFFFFFFFF:
                    comp = struct.unpack_from("<Q", extra, offset)[0]
                break
            extra = extra[4 + length:]
        else:
            raise OSError("Missing ZIP64 sizes")
    return name, method, crc, comp, raw


def extract(stream, path, method, crc, compressed, raw):
    stage = path.with_suffix(".partial")
    inflate = zlib.decompressobj(-15) if method == 8 else None
    sha, checksum, total = hashlib.sha256(), 0, 0
    remaining = compressed
    with stage.open("wb") as destination:
        while remaining:
            size = min(remaining, 4 * 1024 * 1024)
            block = read_exact(stream, size)
            remaining -= size
            output = inflate.decompress(block) if inflate else block
            destination.write(output)
            sha.update(output)
            checksum = zlib.crc32(output, checksum)
            total += len(output)
            if total // (256 * 1024**2) != (total - len(output)) // (256 * 1024**2):
                print(f"{path.name}: {total / 1024**2:.0f} MiB extracted", flush=True)
    if total != raw or checksum != crc or (inflate is not None and not inflate.eof):
        raise OSError(f"{path.name}: length or CRC mismatch")
    stage.replace(path)
    return sha.hexdigest()


def fetch(root, names, reader_factory=RangeReader):
    root.mkdir(parents=True, exist_ok=True)
    pending = set(names)
    for name in names:
        existing = root / name
        if existing.is_file() and existing.with_suffix(".json").is_file():
            recorded = json.loads(existing.with_suffix(".json").read_text(encoding="utf-8"))
            if existing.stat().st_size != recorded["bytes"]:
                raise OSError(f"{name}: existing file size differs from its manifest")
            pending.remove(name)
    if not pending:
        return
    with reader_factory() as remote, ZipFile(remote) as outer:
        nested, = [item for item in outer.infolist() if Path(item.filename).name == "data_set.zip"]
        with outer.open(nested) as stream:
            while pending:
                member, method, crc, compressed, raw = local_entry(stream)
                name = Path(member).name
                if name not in pending:
                    if compressed:
                        print(f"Passing over {member} ({compressed:,} compressed bytes)", flush=True)
                        stream.seek(compressed, 1)
                    continue
                path = root / name
                print(f"{name}: {compressed:,} compressed bytes", flush=True)
                sha256 = extract(stream, path, method, crc, compressed, raw)
                path.with_suffix(".json").write_text(json.dumps({
                    "source": URL, "archive_etag": remote.etag, "member": member,
                    "bytes": raw, "crc32": f"{crc:08x}", "sha256": sha256,
                }, indent=2), encoding="utf-8")
                pending.remove(name)
                print(f"{name}: verified nested ZIP CRC and saved SHA-256", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("members", nargs="*")
    args = parser.parse_args()
    names = args.members or FILES
    if not set(names).issubset(FILES):
        parser.error("Unsupported member name")
    fetch(args.root, names)
