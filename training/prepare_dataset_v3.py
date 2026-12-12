from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(r"C:\AI\ZYRNEXA")
RAW_DIR = PROJECT_ROOT / "data" / "raw"
V3_DIR = PROJECT_ROOT / "data" / "v3"

CLEANED_DIR = V3_DIR / "cleaned"
TRAIN_DIR = V3_DIR / "train"
VALIDATION_DIR = V3_DIR / "validation"

MANIFEST_PATH = V3_DIR / "manifest.json"
STATS_PATH = V3_DIR / "statistics.json"

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".sql",
    ".html",
    ".css",
}

MAX_FILE_SIZE = 2 * 1024 * 1024
VALIDATION_RATIO = 0.10


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_text(text: str) -> str:
    """
    Normalize text while preserving meaningful source-code structure.
    """

    # Normalize Unicode representation.
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove NUL characters.
    text = text.replace("\x00", "")

    # Remove a small set of problematic control characters while
    # preserving tabs, newlines, and ordinary printable characters.
    cleaned_chars = []

    for char in text:
        category = unicodedata.category(char)

        if char in ("\n", "\t"):
            cleaned_chars.append(char)
            continue

        if category.startswith("C"):
            continue

        cleaned_chars.append(char)

    text = "".join(cleaned_chars)

    # Remove trailing spaces/tabs from every line.
    text = "\n".join(
        line.rstrip(" \t")
        for line in text.split("\n")
    )

    # Collapse excessive blank lines.
    text = re.sub(r"\n{4,}", "\n\n\n", text)

    # Ensure the document ends cleanly.
    text = text.strip()

    return text


def read_text_file(path: Path) -> str:
    """
    Read UTF-8 text with a small fallback for files containing a BOM.
    """

    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(
            encoding="utf-8",
            errors="replace",
        )


def build_cleaned_name(relative_path: Path) -> str:
    """
    Convert a raw relative path into a unique V3 filename.

    Example:
        systems/http/example.txt
    becomes:
        systems__http__example.txt
    """

    parts = list(relative_path.parts)

    if len(parts) == 1:
        return parts[0]

    return "__".join(parts)


def stable_split(relative_path: str) -> str:
    """
    Deterministically assign files to train or validation.

    The split is based on SHA-256 rather than random state, so
    rerunning the preparation script produces the same result.
    """

    digest = hashlib.sha256(
        relative_path.encode("utf-8")
    ).hexdigest()

    value = int(digest[:8], 16) / 0xFFFFFFFF

    if value < VALIDATION_RATIO:
        return "validation"

    return "train"


def collect_raw_files() -> list[Path]:
    files = []

    for path in RAW_DIR.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            size = path.stat().st_size
        except OSError:
            continue

        if size > MAX_FILE_SIZE:
            print(f"[SKIP] Too large: {path}")
            continue

        files.append(path)

    return sorted(files)


def write_cleaned_document(
    relative_path: Path,
    text: str,
    split: str,
) -> Path:

    cleaned_name = build_cleaned_name(relative_path)

    cleaned_path = CLEANED_DIR / cleaned_name
    split_dir = TRAIN_DIR if split == "train" else VALIDATION_DIR
    split_path = split_dir / cleaned_name

    cleaned_path.write_text(
        text,
        encoding="utf-8",
    )

    split_path.write_text(
        text,
        encoding="utf-8",
    )

    return cleaned_path


def main() -> None:

    for directory in (
        CLEANED_DIR,
        TRAIN_DIR,
        VALIDATION_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    raw_files = collect_raw_files()

    manifest: list[dict[str, Any]] = []

    seen_hashes: dict[str, str] = {}

    skipped_empty = 0
    skipped_duplicate = 0
    processed = 0

    total_raw_bytes = 0
    total_cleaned_bytes = 0

    train_count = 0
    validation_count = 0

    train_bytes = 0
    validation_bytes = 0

    for raw_path in raw_files:

        relative_path = raw_path.relative_to(RAW_DIR)
        relative_string = relative_path.as_posix()

        raw_bytes = raw_path.read_bytes()
        raw_size = len(raw_bytes)

        total_raw_bytes += raw_size

        text = read_text_file(raw_path)
        cleaned = normalize_text(text)

        if not cleaned:
            skipped_empty += 1

            print(f"[SKIP EMPTY] {relative_string}")
            continue

        cleaned_bytes = cleaned.encode("utf-8")
        cleaned_size = len(cleaned_bytes)

        content_hash = sha256_bytes(cleaned_bytes)

        if content_hash in seen_hashes:
            skipped_duplicate += 1

            print(
                f"[SKIP DUPLICATE] {relative_string} "
                f"== {seen_hashes[content_hash]}"
            )

            continue

        seen_hashes[content_hash] = relative_string

        split = stable_split(relative_string)

        cleaned_path = write_cleaned_document(
            relative_path,
            cleaned,
            split,
        )

        total_cleaned_bytes += cleaned_size
        processed += 1

        if split == "train":
            train_count += 1
            train_bytes += cleaned_size
        else:
            validation_count += 1
            validation_bytes += cleaned_size

        manifest.append(
            {
                "source": relative_string,
                "cleaned_file": cleaned_path.relative_to(V3_DIR).as_posix(),
                "extension": raw_path.suffix.lower(),
                "raw_bytes": raw_size,
                "cleaned_bytes": cleaned_size,
                "characters": len(cleaned),
                "lines": cleaned.count("\n") + 1,
                "sha256": content_hash,
                "split": split,
            }
        )

    manifest.sort(
        key=lambda item: item["source"]
    )

    statistics = {
        "version": "v3",
        "raw_directory": str(RAW_DIR),
        "output_directory": str(V3_DIR),
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "max_file_size_bytes": MAX_FILE_SIZE,
        "validation_ratio": VALIDATION_RATIO,
        "raw_files_discovered": len(raw_files),
        "processed_files": processed,
        "skipped_empty_files": skipped_empty,
        "skipped_duplicate_files": skipped_duplicate,
        "raw_total_bytes": total_raw_bytes,
        "cleaned_total_bytes": total_cleaned_bytes,
        "train": {
            "files": train_count,
            "bytes": train_bytes,
        },
        "validation": {
            "files": validation_count,
            "bytes": validation_bytes,
        },
        "extensions": {},
    }

    extension_stats: dict[str, dict[str, int]] = {}

    for item in manifest:
        extension = item["extension"]

        if extension not in extension_stats:
            extension_stats[extension] = {
                "files": 0,
                "bytes": 0,
            }

        extension_stats[extension]["files"] += 1
        extension_stats[extension]["bytes"] += item["cleaned_bytes"]

    statistics["extensions"] = extension_stats

    MANIFEST_PATH.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    STATS_PATH.write_text(
        json.dumps(
            statistics,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 60)
    print("ZYRNEXA V3 DATASET PREPARATION COMPLETE")
    print("=" * 60)

    print(f"Raw files discovered : {len(raw_files)}")
    print(f"Processed files      : {processed}")
    print(f"Skipped empty        : {skipped_empty}")
    print(f"Skipped duplicates   : {skipped_duplicate}")

    print()
    print(f"Raw bytes             : {total_raw_bytes:,}")
    print(f"Cleaned bytes         : {total_cleaned_bytes:,}")

    print()
    print("TRAIN")
    print(f"  Files               : {train_count}")
    print(f"  Bytes               : {train_bytes:,}")

    print()
    print("VALIDATION")
    print(f"  Files               : {validation_count}")
    print(f"  Bytes               : {validation_bytes:,}")

    print()
    print(f"Manifest              : {MANIFEST_PATH}")
    print(f"Statistics            : {STATS_PATH}")


if __name__ == "__main__":
    main()
