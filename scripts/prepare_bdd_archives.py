"""Stage a deterministic BDD100K subset from Berkeley's image and per-image label ZIPs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile


NAME = re.compile(r"[A-Za-z0-9_-]+\.jpg\Z")
IMAGE_BLOCK = 1024 * 1024


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a byte-range HTTP archive."""

    def __init__(self, url, cache_dir):
        self.url = url
        with urlopen(Request(url, method="HEAD"), timeout=20) as response:
            self.length = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag")
        self.position = 0
        self.start = -1
        self.buffer = b""
        self.cache = TemporaryDirectory(prefix="visionx-zip-", dir=cache_dir)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.length}[whence]
        if base + offset < 0:
            raise OSError("Negative archive seek")
        self.position = base + offset
        return self.position

    def close(self):
        if not self.closed and hasattr(self, "cache"):
            self.cache.cleanup()
        super().close()

    def _fetch(self, start):
        cached = Path(self.cache.name) / str(start)
        if cached.is_file():
            return cached
        end = min(start + IMAGE_BLOCK, self.length) - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        for attempt in range(3):
            try:
                with urlopen(Request(self.url, headers=headers), timeout=35) as response:
                    expected = f"bytes {start}-{end}/{self.length}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Image host did not return the requested archive range.")
                    data = response.read(end - start + 1)
                    if len(data) != end - start + 1:
                        raise OSError("Incomplete image archive response.")
                    cached.write_bytes(data)
                    return cached
            except (OSError, URLError):
                if attempt == 2:
                    raise

    def _preload_blocks(self, blocks):
        with ThreadPoolExecutor(max_workers=24) as pool:
            for _ in pool.map(self._fetch, sorted(blocks)):
                pass

    def preload(self, entries):
        blocks = set()
        for info in entries:
            start = info.header_offset // IMAGE_BLOCK * IMAGE_BLOCK
            # A ZIP local header can contain a 16-bit name and a 16-bit extra field.
            end = min(self.length, info.header_offset + info.compress_size + 131100)
            blocks.update(range(start, end, IMAGE_BLOCK))
        self._preload_blocks(blocks)

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.length, self.position + size)
        blocks = []
        if end - self.position > IMAGE_BLOCK:
            first = self.position // IMAGE_BLOCK * IMAGE_BLOCK
            self._preload_blocks(range(first, end, IMAGE_BLOCK))
        while self.position < end:
            if not self.start <= self.position < self.start + len(self.buffer):
                self.start = self.position // IMAGE_BLOCK * IMAGE_BLOCK
                self.buffer = self._fetch(self.start).read_bytes()
            offset = self.position - self.start
            chunk = self.buffer[offset:offset + end - self.position]
            blocks.append(chunk)
            self.position += len(chunk)
        return b"".join(blocks)


def members(archive, split, extension):
    result = {}
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if path.parts[-3:-1] != ("100k", split) or path.suffix != extension:
            continue
        name = path.stem + ".jpg"
        if not NAME.fullmatch(name) or ".." in path.parts:
            continue
        if name in result:
            raise ValueError(f"Duplicate archive member for {split}/{name}")
        result[name] = info
    return result


def labels_for(archive, info, filename):
    if info.file_size > 2 * 1024 * 1024:
        raise ValueError("annotation file exceeds 2 MiB")
    record = json.loads(archive.read(info))
    if record["name"] not in (filename, filename[:-4]) or len(record["frames"]) != 1:
        raise ValueError("annotation filename or frame mismatch")
    objects = record["frames"][0]["objects"]
    if not isinstance(objects, list):
        raise ValueError("missing object list")
    return [{"category": item["category"]} for item in objects if "box2d" in item]


def stage_split(split, limit, root, image_archive, annotation_archive):
    images = members(image_archive, split, ".jpg")
    labels = members(annotation_archive, split, ".json")
    names = sorted(images.keys() & labels.keys(), key=lambda name: images[name].header_offset)
    base = root / "images/100k" / split
    base.mkdir(parents=True)
    selected = []
    skipped = []
    print(f"{split}: {len(names)} JPEGs matched to annotation filenames", flush=True)
    for start in range(0, len(names), max(limit, 100)):
        batch = names[start:start + max(limit, 100)]
        if isinstance(annotation_archive.fp, RangeFile):
            annotation_archive.fp.preload(labels[name] for name in batch)
        for name in batch:
            entry = images[name]
            try:
                categories = labels_for(annotation_archive, labels[name], name)
                if entry.file_size > 4 * 1024 * 1024:
                    raise ValueError("image file exceeds 4 MiB")
            except (ValueError, TypeError, KeyError) as error:
                skipped.append({"filename": name, "reason": str(error)})
                continue
            selected.append({"name": name, "labels": categories})
            if len(selected) == limit:
                break
        if len(selected) == limit:
            break
    if len(selected) != limit:
        raise ValueError(f"Only {len(selected)} annotated {split} images found, expected {limit}.")
    if isinstance(image_archive.fp, RangeFile):
        image_archive.fp.preload(images[entry["name"]] for entry in selected)
    for annotation in selected:
        name = annotation["name"]
        (base / name).write_bytes(image_archive.read(images[name]))
    annotation_file = root / "labels/berkeley_per_image" / f"det_{split}.json"
    annotation_file.parent.mkdir(parents=True, exist_ok=True)
    annotation_file.write_text(json.dumps(selected, separators=(",", ":")), encoding="utf-8")
    print(f"{split}: staged {len(selected)} annotated images", flush=True)
    return {"matched_candidates": len(names), "staged": len(selected), "skipped_candidates": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="Path or byte-range HTTP(S) URL of Berkeley's 100K images ZIP")
    parser.add_argument("--labels", required=True, help="Path or byte-range HTTP(S) URL of Berkeley's per-image labels ZIP")
    parser.add_argument("--license", required=True, type=Path, help="BDD100K license notice")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train", type=int, default=5200)
    parser.add_argument("--val", type=int, default=30)
    parser.add_argument("--test", type=int, default=0, help="Test images to stage when the archive includes test labels")
    args = parser.parse_args()
    if not (0 <= args.train <= 70000 and 0 <= args.val <= 10000 and 0 <= args.test <= 20000
            and args.train + args.val + args.test > 0) or args.output.exists():
        parser.error("Supply a new dataset directory and valid counts for the desired splits.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    remote_labels = args.labels.startswith(("https://", "http://"))
    labels_sha256 = None
    if not remote_labels:
        with open(args.labels, "rb") as file:
            labels_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    def archive_file(path):
        if path.startswith(("https://", "http://")):
            return RangeFile(path, args.output.parent)
        return open(path, "rb")

    with (
        archive_file(args.images) as source,
        archive_file(args.labels) as labels,
        ZipFile(source) as images,
        ZipFile(labels) as annotations,
    ):
        with TemporaryDirectory(prefix="visionx-prepare-", dir=args.output.parent) as temporary:
            root = Path(temporary) / "bdd100k"
            info = {
                "images_source": args.images,
                "images_etag": getattr(source, "etag", None),
                "annotations_source": args.labels,
                "annotations_etag": getattr(labels, "etag", None),
                "annotations_sha256": labels_sha256,
                "sampling": "first matched JPEGs in the original image archive order, independently per split",
            }
            for split in ("train", "val", "test"):
                count = getattr(args, split)
                if count:
                    info[split] = stage_split(split, count, root, images, annotations)
            shutil.copyfile(args.license, root / "BDD100K-LICENSE.txt")
            (root / "provenance.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            root.rename(args.output)
    print(f"Staged {args.train} train, {args.val} validation and {args.test} test images in {args.output}")


if __name__ == "__main__":
    main()
