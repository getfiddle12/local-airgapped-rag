"""Ingest PDF pages from ./data into a local or remote Qdrant collection."""

import argparse
import json
import os
import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pymupdf
import ollama
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models


load_dotenv()
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "technical_docs")
EMBED_MODEL = "nomic-embed-text:latest"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
CATALOG_PATH = Path(__file__).parent / "catalog.json"
DOMAIN_FOLDERS = {
    "01_RAG_Cyber": "cyber",
    "02_RAG_AI_Agents": "ai_agents",
    "03_RAG_Scripting_Code": "scripting",
}
EMBED_BATCH_SIZE = 32


def domain_for_path(pdf_path: Path, source_dir: Path) -> str:
    """Return the curated domain for a PDF, or general for flat directories."""
    try:
        relative_path = pdf_path.relative_to(source_dir)
    except ValueError:
        relative_path = pdf_path
    for part in relative_path.parts[:-1]:
        if part in DOMAIN_FOLDERS:
            return DOMAIN_FOLDERS[part]
    return "general"


def point_id(domain: str, source_file: str, page_number: int, chunk_index: int) -> str:
    """Build the existing deterministic UUID from source, page, and chunk."""
    return str(uuid5(
        NAMESPACE_URL,
        f"{domain}:{source_file}:p{page_number}:c{chunk_index}",
    ))


def catalog_key(collection: str, domain: str, source_file: str) -> tuple[str, str, str]:
    """Identify a catalog entry within its collection and domain."""
    return collection, domain, source_file


def ensure_collection(
    qdrant: QdrantClient,
    collection: str,
    vector_size: int,
    hybrid: bool,
) -> None:
    """Create a compatible collection and its keyword payload indexes."""
    exists = qdrant.collection_exists(collection)
    if not exists:
        if hybrid:
            qdrant.create_collection(
                collection_name=collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=vector_size, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
        else:
            qdrant.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=vector_size, distance=models.Distance.COSINE
                ),
            )
    elif hybrid:
        info = qdrant.get_collection(collection)
        vectors = info.config.params.vectors
        sparse_vectors = info.config.params.sparse_vectors or {}
        if not isinstance(vectors, dict) or "dense" not in vectors or "bm25" not in sparse_vectors:
            raise SystemExit(
                f"Collection {collection!r} is not configured for hybrid vectors; "
                "use a new collection or omit --hybrid."
            )

    for field in ("domain", "source_file"):
        qdrant.create_payload_index(
            collection_name=collection,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def chunk_text(text: str) -> list[str]:
    """Split text near paragraph, line, and sentence boundaries."""
    if not text:
        return []

    units = []
    for paragraph in re.split(r"\n\s*\n", text):
        for line in paragraph.splitlines():
            units.extend(re.split(r"(?<=[.!?])\s+", line.strip()))
    units = [unit.strip() for unit in units if unit.strip()]

    # Split unusually long sentences at whitespace so words/commands stay whole.
    pieces = []
    for unit in units:
        while len(unit) > CHUNK_SIZE:
            boundary = unit.rfind(" ", 0, CHUNK_SIZE + 1)
            if boundary < 1:
                boundary = CHUNK_SIZE
            pieces.append(unit[:boundary].strip())
            unit = unit[boundary:].strip()
        if unit:
            pieces.append(unit)

    chunks = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n{piece}" if current else piece
        if len(candidate) <= CHUNK_SIZE:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = piece
        else:
            current = piece
    if current:
        chunks.append(current)

    overlapped = []
    for index, chunk in enumerate(chunks):
        if index:
            overlap = chunks[index - 1][-CHUNK_OVERLAP:].lstrip()
            overlap = overlap.split(" ", 1)[-1] if " " in overlap else ""
            if overlap and len(overlap) + len(chunk) + 1 <= CHUNK_SIZE:
                chunk = f"{overlap}\n{chunk}"
        overlapped.append(chunk)
    return overlapped


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into Qdrant.")
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Qdrant collection to update (default: {COLLECTION_NAME})",
    )
    parser.add_argument(
        "--dir",
        default="data",
        help="directory to scan recursively for PDF files (default: data)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the selected Qdrant collection before ingesting (default: False)",
    )
    parser.add_argument(
        "--limit-files",
        type=int,
        default=None,
        help="maximum PDFs to process per domain folder (default: None)",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="use named dense and BM25 vectors (default: False)",
    )
    args = parser.parse_args()
    if args.limit_files is not None and args.limit_files < 1:
        parser.error("--limit-files must be 1 or greater")

    load_dotenv(Path(__file__).parent / ".env")
    ollama_key = os.getenv("OLLAMA_API_KEY")
    qdrant_key = os.getenv("QDRANT_API_KEY")
    ollama_headers = (
        {"Authorization": f"Bearer {ollama_key}"} if ollama_key else {}
    )
    ollama_client = ollama.Client(
        host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        headers=ollama_headers,
    )
    qdrant = QdrantClient(
        url=os.getenv("QDRANT_HOST", "http://localhost:6333"),
        api_key=qdrant_key,
    )

    source_dir = Path(args.dir).expanduser()
    pdf_paths = sorted(source_dir.rglob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDF files found in {source_dir}")
    grouped_paths: dict[str, list[Path]] = {}
    for pdf_path in pdf_paths:
        domain = domain_for_path(pdf_path, source_dir)
        grouped_paths.setdefault(domain, []).append(pdf_path)
    if args.limit_files is not None:
        pdf_paths = [
            pdf_path
            for domain_paths in grouped_paths.values()
            for pdf_path in domain_paths[:args.limit_files]
        ]

    try:
        existing_catalog = json.loads(CATALOG_PATH.read_text())
    except FileNotFoundError:
        existing_catalog = []
    existing_entries = {
        catalog_key(
            entry.get("collection", COLLECTION_NAME),
            entry.get("domain", "general"),
            entry["source_file"],
        ): entry
        for entry in existing_catalog
        if isinstance(entry, dict) and "source_file" in entry
    } if isinstance(existing_catalog, list) else {}

    if args.recreate and qdrant.collection_exists(args.collection):
        qdrant.delete_collection(collection_name=args.collection)

    total_chunks = 0
    processed_count = 0
    collection_ready = False
    catalog_updates = {}
    for pdf_path in pdf_paths:
        domain = domain_for_path(pdf_path, source_dir)
        source_file = pdf_path.name
        chunks: list[dict] = []
        with pymupdf.open(pdf_path) as document:
            catalog_entry = {
                "source_file": source_file,
                "collection": args.collection,
                "domain": domain,
                "page_count": len(document),
                "toc": [
                    {"level": level, "title": title, "page": page}
                    for level, title, page in document.get_toc()
                ],
            }
            catalog_updates[catalog_key(args.collection, domain, source_file)] = catalog_entry
            for page_index, page in enumerate(document, start=1):
                for chunk_index, text in enumerate(chunk_text(page.get_text())):
                    chunks.append(
                        {
                            "text": text,
                            "source_file": source_file,
                            "page_number": page_index,
                            "chunk_index": chunk_index,
                            "domain": domain,
                        }
                    )
        qdrant.delete(
            collection_name=args.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="domain",
                            match=models.MatchValue(value=domain),
                        ),
                        models.FieldCondition(
                            key="source_file",
                            match=models.MatchValue(value=source_file),
                        ),
                    ]
                )
            ),
            wait=True,
        ) if qdrant.collection_exists(args.collection) else None

        if not chunks:
            processed_count += 1
            continue

        for batch_start in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[batch_start:batch_start + EMBED_BATCH_SIZE]
            embedded = ollama_client.embed(
                model=EMBED_MODEL,
                input=[chunk["text"] for chunk in batch],
            )
            vectors = embedded["embeddings"]
            if len(vectors) != len(batch) or not vectors:
                raise SystemExit("Embedding service returned an unexpected number of vectors")
            vector_size = len(vectors[0])
            if not vector_size or any(len(vector) != vector_size for vector in vectors):
                raise SystemExit("Embedding service returned inconsistent vector dimensions")
            if not collection_ready:
                ensure_collection(qdrant, args.collection, vector_size, args.hybrid)
                collection_ready = True
            points = []
            for chunk, vector in zip(batch, vectors):
                point_vector = vector
                if args.hybrid:
                    point_vector = {
                        "dense": vector,
                        "bm25": models.Document(text=chunk["text"], model="Qdrant/bm25"),
                    }
                points.append(models.PointStruct(
                    id=point_id(
                        chunk["domain"],
                        chunk["source_file"],
                        chunk["page_number"],
                        chunk["chunk_index"],
                    ),
                    vector=point_vector,
                    payload=chunk,
                ))
            qdrant.upsert(collection_name=args.collection, points=points)
            total_chunks += len(points)
        processed_count += 1

    existing_entries.update(catalog_updates)
    CATALOG_PATH.write_text(json.dumps(list(existing_entries.values()), indent=2) + "\n")

    if total_chunks == 0:
        raise SystemExit("No extractable text found in the PDF files")
    print(f"Indexed {total_chunks} chunks from {processed_count} PDF(s) in {args.collection}.")


if __name__ == "__main__":
    main()
