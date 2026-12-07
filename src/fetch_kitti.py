"""Download the exact left-camera frames in the fixed ROB 535 manifest."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
import zipfile
import zlib


URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip"
HEADERS = {"User-Agent": "ROB535-KITTI-experiment/1.0"}
LOCAL_HEADER = struct.Struct("<4s5H3I2H")


class RemoteArchive(io.RawIOBase):
    def __init__(self):
        with urlopen(Request(URL, headers=HEADERS, method="HEAD"), timeout=25) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
        self.position = 0

    def range(self, start, end):
        count = end - start
        if not (0 < count <= 8 * 1024**2 and 0 <= start < end <= self.size):
            raise ValueError(f"Unexpected ZIP range {start}:{end}")
        headers = {**HEADERS, "Range": f"bytes={start}-{end - 1}", "If-Match": self.etag}
        for attempt in range(3):
            try:
                with urlopen(Request(URL, headers=headers), timeout=25) as response:
                    expected = f"bytes {start}-{end - 1}/{self.size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Server did not return the requested ZIP range")
                    data = response.read(count + 1)
                    if len(data) != count:
                        raise OSError(f"Received {len(data)} of {count} ZIP bytes")
                    return data
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        if not 0 <= self.position <= self.size:
            raise OSError("Invalid ZIP position")
        return self.position

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.position + count, self.size)
        if end == self.position:
            return b""
        result = self.range(self.position, end)
        self.position = end
        return result


def read_member(remote, info, next_offset):
    data = remote.range(info.header_offset, next_offset)
    signature, _, flags, compression, *_, name_len, extra_len = LOCAL_HEADER.unpack_from(data)
    if signature != b"PK\x03\x04" or flags & 1 or compression != info.compress_type:
        raise ValueError(f"Unexpected ZIP local header for {info.filename}")
    start = LOCAL_HEADER.size + name_len + extra_len
    if start + info.compress_size > len(data):
        raise ValueError(f"Truncated ZIP member {info.filename}")
    payload = data[start:start + info.compress_size]
    if compression == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(payload, wbits=-15)
    elif compression != zipfile.ZIP_STORED:
        raise ValueError(f"Unsupported ZIP compression {compression}")
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError(f"CRC mismatch for {info.filename}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    splits = json.loads(args.manifest.read_text())["splits"]
    frames = {
        (track["seq"], index)
        for tracks in splits.values()
        for track in tracks
        for index in range(track["start"], track["end"] + 1)
    }
    remote = RemoteArchive()
    with zipfile.ZipFile(remote) as archive:
        entries = sorted(archive.infolist(), key=lambda info: info.header_offset)
        offsets = [info.header_offset for info in entries[1:]] + [archive.start_dir]
        by_name = {info.filename: (info, end) for info, end in zip(entries, offsets, strict=True)}
    for seq in {seq for seq, _ in frames}:
        (args.destination / seq).mkdir(parents=True, exist_ok=True)

    def download(frame):
        seq, index = frame
        filename = f"{index:06d}.png"
        path = args.destination / seq / filename
        info, end = by_name[f"training/image_02/{seq}/{filename}"]
        if info.file_size > 2 * 1024**2:
            raise ValueError(f"Unexpected KITTI image size for {info.filename}")
        if path.is_file():
            existing = path.read_bytes()
            if len(existing) == info.file_size and zlib.crc32(existing) == info.CRC:
                return
        temp = path.with_suffix(".png.part")
        temp.write_bytes(read_member(remote, info, end))
        temp.replace(path)

    print(f"Preparing {len(frames)} unique KITTI frames", flush=True)
    # Download the development split first so it can be inspected while validation is staged.
    dev_frames = {
        (track["seq"], index)
        for track in splits["train"]
        for index in range(track["start"], track["end"] + 1)
    }
    order = sorted(dev_frames) + sorted(frames - dev_frames)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for count, _ in enumerate(workers.map(download, order), 1):
            if count % 100 == 0 or count == len(order):
                print(f"KITTI frames ready {count}/{len(order)}", flush=True)


if __name__ == "__main__":
    main()
