"""Build a compact, domain-scoped index of book table-of-contents entries."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


DOMAINS = ("cyber", "ai_agents", "scripting")


def _valid_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _load_books(catalog_path):
    with Path(catalog_path).open(encoding="utf-8") as catalog_file:
        catalog = json.load(catalog_file)

    if not isinstance(catalog, list):
        raise ValueError("catalog must contain a JSON list")

    books = {}
    for entry in catalog:
        if not isinstance(entry, dict) or entry.get("domain") not in DOMAINS:
            continue
        source_file = entry.get("source_file")
        if not isinstance(source_file, str) or not source_file:
            continue

        previous = books.get(source_file)
        if previous is None:
            books[source_file] = entry
            continue

        print(
            f"Warning: duplicate catalog entries for {source_file}; keeping the entry with a ToC or the latest entry.",
            file=sys.stderr,
        )
        if previous.get("toc") and not entry.get("toc"):
            continue
        else:
            books[source_file] = entry

    return books


def _chapters_for(book, max_level):
    page_count = book.get("page_count", 0)
    if not _valid_int(page_count) or page_count < 0:
        page_count = 0

    toc = book.get("toc")
    if not isinstance(toc, list):
        toc = []

    entries = []
    for item in toc:
        if not isinstance(item, dict):
            continue
        level = item.get("level")
        page = item.get("page")
        title = item.get("title")
        if (
            not _valid_int(level)
            or level > max_level
            or not _valid_int(page)
            or page < 1
            or not isinstance(title, str)
        ):
            continue

        start_page = page
        if page_count > 0:
            start_page = min(max(start_page, 1), page_count)
        entries.append({"level": level, "title": title, "start_page": start_page})

    chapters = []
    for index, entry in enumerate(entries):
        start_page = entry["start_page"]
        if index < len(entries) - 1:
            end_page = max(start_page, entries[index + 1]["start_page"] - 1)
        else:
            end_page = page_count if page_count > 0 else start_page
        chapters.append({**entry, "end_page": end_page})

    return page_count, chapters


def build_index(catalog_path, max_level):
    books = _load_books(catalog_path)
    domains = {domain: [] for domain in DOMAINS}

    for source_file in sorted(books):
        book = books[source_file]
        page_count, chapters = _chapters_for(book, max_level)
        domains[book["domain"]].append(
            {
                "source_file": source_file,
                "page_count": page_count,
                "has_toc": len(chapters) >= 2,
                "chapters": chapters,
            }
        )

    return {"schema_version": "1.0", "domains": domains}


def write_index(index, output_path):
    output_path = Path(output_path)
    serialized = json.dumps(index, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(serialized)
        os.replace(temp_path, output_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def print_stats(index):
    for domain in DOMAINS:
        books = index["domains"][domain]
        chapter_count = sum(len(book["chapters"]) for book in books)
        domain_bytes = len(
            json.dumps(books, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        print(
            f"{domain}: books={len(books)}, chapters={chapter_count}, "
            f"estimated_tokens={domain_bytes // 4}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a domain-scoped ToC index from catalog.json.")
    parser.add_argument(
        "--catalog",
        default="catalog.json",
        help="catalog JSON input path (default: catalog.json)",
    )
    parser.add_argument(
        "--output",
        default="toc_index.json",
        help="ToC index output path (default: toc_index.json)",
    )
    parser.add_argument(
        "--max-level",
        type=int,
        default=2,
        help="maximum ToC heading level to include (default: 2)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="print per-domain book, chapter, and estimated token counts (default: off)",
    )
    args = parser.parse_args(argv)

    index = build_index(args.catalog, args.max_level)
    write_index(index, args.output)
    if args.stats:
        print_stats(index)


if __name__ == "__main__":
    main()
