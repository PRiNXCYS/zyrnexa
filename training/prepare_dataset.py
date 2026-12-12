import json
import random
import hashlib
from pathlib import Path


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRAIN_DIR = PROJECT_ROOT / "data" / "train"
VALIDATION_DIR = PROJECT_ROOT / "data" / "validation"

TRAIN_FILE = TRAIN_DIR / "train.txt"
VALIDATION_FILE = VALIDATION_DIR / "validation.txt"

MANIFEST_FILE = PROJECT_ROOT / "data" / "cleaned" / "manifest.json"


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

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

VALIDATION_RATIO = 0.10
RANDOM_SEED = 42

MIN_DOCUMENT_LENGTH = 30
MAX_FILE_SIZE = 2 * 1024 * 1024


# --------------------------------------------------
# CLEANING
# --------------------------------------------------

def clean_document(text):

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Remove trailing whitespace from lines
    lines = [
        line.rstrip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Remove excessive blank lines
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")

    return text.strip()


# --------------------------------------------------
# DOCUMENT HASHING
# --------------------------------------------------

def get_document_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# LOAD DOCUMENTS
# --------------------------------------------------

def load_documents():

    documents = []
    seen_hashes = set()

    skipped = 0
    duplicates = 0

    print("Scanning raw dataset directory...")
    print()

    for file_path in RAW_DIR.rglob("*"):

        if not file_path.is_file():
            continue

        # Only accept supported file types
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        # Skip files that are too large
        if file_path.stat().st_size > MAX_FILE_SIZE:
            print(f"Skipped large file: {file_path.name}")
            skipped += 1
            continue

        try:

            text = file_path.read_text(
                encoding="utf-8"
            )

        except UnicodeDecodeError:

            print(f"Skipped invalid UTF-8: {file_path.name}")
            skipped += 1
            continue

        except OSError as error:

            print(f"Could not read {file_path.name}: {error}")
            skipped += 1
            continue

        text = clean_document(text)

        if len(text) < MIN_DOCUMENT_LENGTH:
            skipped += 1
            continue

        document_hash = get_document_hash(text)

        if document_hash in seen_hashes:
            duplicates += 1
            continue

        seen_hashes.add(document_hash)

        documents.append({
            "source": str(file_path.relative_to(RAW_DIR)),
            "text": text,
        })

    return documents, skipped, duplicates


# --------------------------------------------------
# SPLIT DATASET
# --------------------------------------------------

def split_dataset(documents):

    random.seed(RANDOM_SEED)

    random.shuffle(documents)

    if len(documents) < 2:

        raise ValueError(
            "At least two unique documents are required "
            "to create separate training and validation sets. "
            "Add more source files to data/raw."
        )

    validation_count = max(
        1,
        round(len(documents) * VALIDATION_RATIO)
    )

    validation_count = min(
        validation_count,
        len(documents) - 1
    )

    validation_documents = documents[:validation_count]
    train_documents = documents[validation_count:]

    return train_documents, validation_documents


# --------------------------------------------------
# SAVE DATASET
# --------------------------------------------------

def save_documents(documents, output_path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for document in documents:

            file.write(document["text"])
            file.write("\n\n")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("ZYRNEXA DATASET PREPARATION")
    print("=" * 55)
    print()

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"Source directory: {RAW_DIR}")
    print()

    documents, skipped, duplicates = load_documents()

    print(f"Unique documents: {len(documents)}")
    print(f"Skipped files: {skipped}")
    print(f"Duplicate documents: {duplicates}")
    print()

    if not documents:

        print("No usable documents found.")
        print("Add files to data/raw and run again.")
        return

    train_documents, validation_documents = split_dataset(
        documents
    )

    save_documents(
        train_documents,
        TRAIN_FILE
    )

    save_documents(
        validation_documents,
        VALIDATION_FILE
    )

    train_characters = sum(
        len(document["text"])
        for document in train_documents
    )

    validation_characters = sum(
        len(document["text"])
        for document in validation_documents
    )

    manifest = {
        "total_documents": len(documents),
        "training_documents": len(train_documents),
        "validation_documents": len(validation_documents),
        "skipped_files": skipped,
        "duplicate_documents": duplicates,
        "training_characters": train_characters,
        "validation_characters": validation_characters,
        "random_seed": RANDOM_SEED,
        "sources": [
            document["source"]
            for document in documents
        ],
    }

    MANIFEST_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with MANIFEST_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2
        )

    print("=" * 55)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 55)
    print()

    print(f"Training documents: {len(train_documents)}")
    print(f"Validation documents: {len(validation_documents)}")

    print()

    print(f"Training characters: {train_characters:,}")
    print(f"Validation characters: {validation_characters:,}")

    print()

    print(f"Training file: {TRAIN_FILE}")
    print(f"Validation file: {VALIDATION_FILE}")
    print(f"Manifest: {MANIFEST_FILE}")


if __name__ == "__main__":
    main()