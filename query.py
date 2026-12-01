"""Ask a question using PDF chunks stored in Qdrant."""

import argparse
from contextlib import redirect_stdout
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import ollama
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models


load_dotenv()
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "technical_docs")
EMBED_MODEL = "nomic-embed-text:latest"
GENERATION_MODEL = "qwen3:14b"
TOP_K = 15
CATALOG_PATH = Path(__file__).parent / "catalog.json"
TOC_INDEX_PATH = Path(__file__).parent / "toc_index.json"
MAX_CONTEXT_CHUNKS = 40
MAX_CONTEXT_CHARS = 24000
QUERY_DOMAINS = ("cyber", "ai_agents", "scripting", "general")
SMART_SCOPE = {"_smart": True}


def parse_page_range(value: str) -> tuple[int, int]:
    """Parse an inclusive, 1-based START:END page range."""
    match = re.fullmatch(r"([0-9]+):([0-9]+)", value)
    if not match:
        raise ValueError("--page-range must use START:END with integer pages")
    start, end = (int(part) for part in match.groups())
    if start < 1 or end < 1:
        raise ValueError("--page-range pages must be 1 or greater")
    if start > end:
        raise ValueError("--page-range START must be less than or equal to END")
    return start, end


def make_json_result(
    args: argparse.Namespace,
    question: str,
    selected_book: dict[str, Any] | None,
    citations: list[dict[str, Any]],
    answer: str | None,
    started_at: float,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "query": question,
        "filters": {
            "collection": args.collection,
            "domain": args.domain,
            "book": args.book,
            "page_range": list(args.page_range) if args.page_range else None,
        },
        "mode": "retrieve_only" if args.retrieve_only else "rag",
        "answer": answer,
        "citations": citations,
        "meta": {
            "embed_model": EMBED_MODEL,
            "chat_model": GENERATION_MODEL,
            "window": args.window,
            "result_count": len(citations),
            "latency_ms": int((time.monotonic() - started_at) * 1000),
        },
    }


def book_alias(book: dict[str, Any]) -> str:
    """Return the catalog alias or derive one from the filename stem."""
    alias = book.get("alias")
    if alias:
        return str(alias)
    stem = Path(str(book.get("source_file", ""))).stem
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")


def load_books(collection: str, domain: str | None = None) -> list[dict[str, Any]]:
    try:
        catalog = json.loads(CATALOG_PATH.read_text())
    except (OSError, json.JSONDecodeError) as error:
        print(f"Could not read {CATALOG_PATH.name}: {error}")
        raise SystemExit(1) from error
    if not isinstance(catalog, list):
        print(f"{CATALOG_PATH.name} must contain a list of books.")
        raise SystemExit(1)
    return [
        book for book in catalog
        if isinstance(book, dict)
        and book.get("source_file")
        and book.get("collection", COLLECTION_NAME) == collection
        and (domain is None or book.get("domain") == domain)
    ]


def print_books(books: list[dict[str, Any]]) -> None:
    if not books:
        print("No books found for this collection.")
        return
    for book in books:
        print(
            f"{book_alias(book)} | {book['source_file']} | "
            f"{book.get('page_count', '?')} pages | "
            f"[{book.get('domain', 'legacy')}]"
        )


def prompt_numbered_choice(
    prompt: str,
    choices: list[tuple[str, Any]],
    default_index: int,
    start: int = 0,
) -> Any:
    """Print numbered choices and return the selected value."""
    for index, (label, _value) in enumerate(choices, start=start):
        print(f"[{index}] {label}")
    default_choice = default_index + start
    while True:
        response = input(f"{prompt} [{default_choice}]: ").strip()
        if not response:
            return choices[default_index][1]
        if response.isdigit():
            selected_index = int(response) - start
            if 0 <= selected_index < len(choices):
                return choices[selected_index][1]
        print(f"Choose a number from {start} to {start + len(choices) - 1}, or press Enter.")


def prompt_domain(collection: str) -> str | None:
    books = load_books(collection)
    domains = [
        domain for domain in QUERY_DOMAINS
        if any(book.get("domain") == domain for book in books)
    ]
    choices = [("None (all domains)", None)] + [(domain, domain) for domain in domains]
    return prompt_numbered_choice("Filter by domain?", choices, 0)


def prompt_book(
    collection: str,
    domain: str | None,
) -> dict[str, Any] | None:
    books = load_books(collection, domain)
    if domain in {"cyber", "ai_agents", "scripting"} and TOC_INDEX_PATH.is_file():
        print("[Enter] All books in domain (0 also selects all)")
        print("[S] Smart ToC Planner (Ollama narrows books & chapters automatically)")
        for index, book in enumerate(books, start=1):
            print(
                f"[{index}] {book_alias(book)} ({book.get('page_count', '?')} pages) "
                f"[{book.get('domain', 'legacy')}]"
            )
        while True:
            response = input("Filter to a specific book? [Enter/0]: ").strip()
            if not response or response == "0":
                return None
            if response.casefold() == "s":
                return SMART_SCOPE.copy()
            if response.isdigit() and 1 <= int(response) <= len(books):
                return books[int(response) - 1]
            print(f"Choose S, a number from 1 to {len(books)}, or Enter for all books.")
    choices = [("None (all books in scope)", None)] + [
        (
            f"{book_alias(book)} ({book.get('page_count', '?')} pages) "
            f"[{book.get('domain', 'legacy')}]",
            book,
        )
        for book in books
    ]
    return prompt_numbered_choice("Filter to a specific book?", choices, 0)


def prompt_interactive_scope(
    default_collection: str,
) -> tuple[str, str | None, dict[str, Any] | None]:
    """Prompt for collection, domain, and book scope before the interactive REPL."""
    try:
        catalog = json.loads(CATALOG_PATH.read_text())
        catalog = catalog if isinstance(catalog, list) else []
        collections = sorted({
            str(book.get("collection", COLLECTION_NAME))
            for book in catalog
            if isinstance(book, dict) and book.get("source_file")
        })
        collections = [default_collection] + [
            collection for collection in collections
            if collection != default_collection
        ]
        collection_choices = [
            (f"{name}{' (default)' if name == default_collection else ''}", name)
            for name in collections
        ]
        collection_default = collections.index(default_collection)
        collection = prompt_numbered_choice(
            "Select collection", collection_choices, collection_default, start=1
        )

        domain = prompt_domain(collection)
        selected_book = prompt_book(collection, domain)
        return collection, domain, selected_book
    except (EOFError, KeyboardInterrupt):
        print("\nScope selection cancelled; using the default collection and all books.")
        return default_collection, None, None


def prompt_followups(citations: list[dict[str, Any]]) -> list[str]:
    """Create concise follow-ups from retrieved chapter and citation metadata."""
    candidates = []
    for citation in citations:
        chapter = citation.get("chapter") or citation.get("title")
        source = citation.get("source_file")
        if chapter:
            candidates.append(f"What does {chapter} explain in {source}?")
        elif source:
            candidates.append(
                f"What evidence on page {citation.get('page_number', '?')} of {source} supports this?"
            )
    # When the ToC has useful headings, prefer those as grounded prompts.
    try:
        index = json.loads(TOC_INDEX_PATH.read_text(encoding="utf-8"))
        domains = index.get("domains", {}) if isinstance(index, dict) else {}
        books = [book for domain_books in domains.values() for book in domain_books]
        for book in books:
            if not isinstance(book, dict):
                continue
            filename = book.get("source_file")
            if filename and any(c.get("source_file") == filename for c in citations):
                for chapter in book.get("chapters", []):
                    title = chapter.get("title") if isinstance(chapter, dict) else str(chapter)
                    pages = [
                        c.get("page_number") for c in citations
                        if c.get("source_file") == filename
                        and isinstance(c.get("page_number"), int)
                    ]
                    if title and (
                        not isinstance(chapter, dict)
                        or not pages
                        or any(
                            chapter.get("start_page", 0) <= page <= chapter.get("end_page", page)
                            for page in pages
                        )
                    ):
                        candidates.append(f"How does {title} relate to this answer?")
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    return list(dict.fromkeys(candidates))[:3]


def build_query_filter(
    domain: str | None = None,
    selected_book: dict[str, Any] | None = None,
    page_range: tuple[int, int] | None = None,
) -> models.Filter | None:
    """Build optional domain, source, and page filters for a Qdrant query."""
    must_conditions = []
    effective_domain = domain or (selected_book or {}).get("domain")
    if effective_domain:
        must_conditions.append(
            models.FieldCondition(
                key="domain", match=models.MatchValue(value=effective_domain)
            )
        )
    if selected_book:
        must_conditions.append(
            models.FieldCondition(
                key="source_file",
                match=models.MatchValue(value=selected_book["source_file"]),
            )
        )
    if page_range:
        must_conditions.append(
            models.FieldCondition(
                key="page_number",
                range=models.Range(gte=page_range[0], lte=page_range[1]),
            )
        )
    return models.Filter(must=must_conditions) if must_conditions else None


def resolve_book(
    term: str,
    books: list[dict[str, Any]],
    interactive: bool = True,
) -> dict[str, Any] | None:
    normalized = term.casefold()
    exact = [
        book for book in books
        if normalized in {
            book_alias(book).casefold(),
            str(book["source_file"]).casefold(),
        }
    ]
    matches = exact or [
        book for book in books
        if normalized in book_alias(book).casefold()
        or normalized in str(book["source_file"]).casefold()
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        print(f"No book matches {term!r}. Available books:")
        print_books(books)
        return None

    if not interactive:
        print(f"Book term {term!r} is ambiguous; use a more specific alias or filename.")
        return None

    print("Multiple books match. Select one:")
    for index, book in enumerate(matches, start=1):
        print(f"[{index}] {book['source_file']} ({book_alias(book)})")
    while True:
        try:
            selection = input("Book number (or Enter to cancel): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBook selection cancelled.")
            return None
        if not selection:
            print("Book selection cancelled.")
            return None
        if selection.isdigit() and 1 <= int(selection) <= len(matches):
            return matches[int(selection) - 1]
        print(f"Enter a number from 1 to {len(matches)}, or press Enter to cancel.")


def expand_chunks(
    qdrant: QdrantClient,
    collection: str,
    hits: list[Any],
    window: int,
) -> list[tuple[dict[str, Any], float | None]]:
    """Fetch same-book chunks near each hit and return them in page order."""
    points_by_key: dict[tuple[str, str, int, int], tuple[dict[str, Any], float | None]] = {}
    for hit in hits:
        payload = hit.payload or {}
        source_file = payload.get("source_file")
        page = payload.get("page_number")
        if not source_file or not isinstance(page, int):
            continue
        hit_key = (
            payload.get("domain", ""), source_file, page, payload.get("chunk_index", -1)
        )
        points_by_key[hit_key] = (payload, hit.score)

    for hit in hits:
        payload = hit.payload or {}
        source_file = payload.get("source_file")
        page = payload.get("page_number")
        if not source_file or not isinstance(page, int):
            continue
        must_conditions = [
            models.FieldCondition(
                key="source_file", match=models.MatchValue(value=source_file)
            ),
            models.FieldCondition(
                key="page_number",
                range=models.Range(gte=max(1, page - window), lte=page + window),
            ),
        ]
        hit_domain = payload.get("domain")
        if hit_domain:
            must_conditions.append(
                models.FieldCondition(
                    key="domain", match=models.MatchValue(value=hit_domain)
                )
            )
        scroll_filter = models.Filter(must=must_conditions)
        offset = None
        while True:
            points, offset = qdrant.scroll(
                collection_name=collection,
                scroll_filter=scroll_filter,
                limit=MAX_CONTEXT_CHUNKS * 2,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                neighbor = point.payload or {}
                neighbor_page = neighbor.get("page_number")
                chunk_index = neighbor.get("chunk_index")
                filename = neighbor.get("source_file")
                if not filename or not isinstance(neighbor_page, int):
                    continue
                key = (
                    neighbor.get("domain", ""),
                    filename,
                    neighbor_page,
                    chunk_index if isinstance(chunk_index, int) else -1,
                )
                points_by_key.setdefault(key, (neighbor, None))
            if offset is None or len(points_by_key) >= MAX_CONTEXT_CHUNKS * 2:
                break
        if len(points_by_key) >= MAX_CONTEXT_CHUNKS * 2:
            break

    return sorted(
        points_by_key.values(),
        key=lambda item: (
            str(item[0].get("source_file", "")),
            item[0].get("page_number", 0),
            item[0].get("chunk_index", 0),
        ),
    )


def _run_query(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.window < 0:
        raise ValueError("--window must be zero or greater")
    if args.json and not args.question:
        raise ValueError("--json requires a question argument")
    if args.json and args.list_books:
        raise ValueError("--json cannot be combined with --list-books")
    books = load_books(args.collection, args.domain) if args.list_books or args.book else []
    if args.list_books:
        print_books(books)
        return
    selected_book = None
    if args.question is None and args.manual:
        args.collection, args.domain, selected_book = prompt_interactive_scope(
            args.collection
        )
        if selected_book and selected_book.get("_smart"):
            args.smart = True
            selected_book = None
    elif args.book:
        selected_book = resolve_book(
            args.book, books, interactive=args.question is None and not args.json
        )
    if args.book and selected_book is None:
        if args.json:
            raise ValueError(f"No book matches {args.book!r}.")
        return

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
    qdrant_url = os.getenv("QDRANT_HOST", "http://localhost:6333")
    qdrant_options = {"url": qdrant_url}
    qdrant_host = urlparse(qdrant_url).hostname
    if qdrant_key and (
        qdrant_url.lower().startswith("https://")
        or qdrant_host not in {"localhost", "127.0.0.1", "::1"}
    ):
        qdrant_options["api_key"] = qdrant_key
    qdrant = QdrantClient(**qdrant_options)
    interactive_followups: list[str] = []

    def answer_question(
        question: str,
        debug: bool,
        history: list[dict[str, str]] | None = None,
        scope: tuple[str | None, dict[str, Any] | None, tuple[int, int] | None] | None = None,
        retrieval_only: bool = False,
    ) -> Any:
        started_at = time.monotonic()
        query_vector = ollama_client.embed(
            model=EMBED_MODEL,
            input=question,
        )["embeddings"][0]
        query_options = {}
        scoped_domain, scoped_book, scoped_page_range = scope or (
            args.domain, selected_book, args.page_range
        )
        query_filter = build_query_filter(scoped_domain, scoped_book, scoped_page_range)
        if query_filter is not None:
            query_options["query_filter"] = query_filter
        results = qdrant.query_points(
            collection_name=args.collection,
            query=query_vector,
            limit=TOP_K,
            score_threshold=0.30,
            with_payload=True,
            **query_options,
        ).points

        # Focus the selected book first, but fall back to its domain or collection
        # when it contains no matching evidence.
        if not results and scoped_book:
            fallback_filter = build_query_filter(scoped_domain, None, scoped_page_range)
            fallback_options = {"query_filter": fallback_filter} if fallback_filter else {}
            results = qdrant.query_points(
                collection_name=args.collection,
                query=query_vector,
                limit=TOP_K,
                score_threshold=0.30,
                with_payload=True,
                **fallback_options,
            ).points

        if not results:
            if retrieval_only:
                return []
            answer = "I don't know based on the provided context."
            if args.json:
                json_answer = None if args.retrieve_only else answer
                return make_json_result(
                    args, question, selected_book, [], json_answer, started_at
                )
            print(answer)
            if history is not None:
                history.extend(
                    [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
                )
                del history[:-6]
            return None

        context_results = (
            expand_chunks(qdrant, args.collection, results, args.window)
            if args.window > 0
            else [(result.payload or {}, result.score) for result in results]
        )
        priority_results = (
            sorted(context_results, key=lambda item: item[1] is None)
            if args.window > 0
            else context_results
        )
        capped_results = []
        context_char_count = 0
        for payload, score in priority_results:
            if len(capped_results) >= MAX_CONTEXT_CHUNKS:
                break
            text = str(payload.get("text", ""))
            marker_overhead = len(str(len(capped_results) + 1)) + 5
            separator_overhead = 2 if capped_results else 0
            remaining_chars = (
                MAX_CONTEXT_CHARS
                - context_char_count
                - marker_overhead
                - separator_overhead
            )
            if remaining_chars <= 0:
                break
            clipped_payload = dict(payload)
            clipped_payload["text"] = text[:remaining_chars]
            capped_results.append((clipped_payload, score))
            context_char_count += (
                min(len(text), remaining_chars)
                + marker_overhead
                + separator_overhead
            )
            if len(text) > remaining_chars:
                break
        if args.window > 0:
            capped_results.sort(
                key=lambda item: (
                    str(item[0].get("source_file", "")),
                    item[0].get("page_number", 0),
                    item[0].get("chunk_index", 0),
                )
            )
        context_results = capped_results
        citations = [
            {
                "source_file": payload.get("source_file"),
                "domain": payload.get("domain"),
                "page_number": payload.get("page_number"),
                "chunk_index": payload.get("chunk_index"),
                "score": score,
                "text": payload.get("text", ""),
            }
            for payload, score in context_results
        ]
        if retrieval_only:
            return citations
        if args.retrieve_only:
            if args.json:
                return make_json_result(
                    args, question, selected_book, citations, None, started_at
                )
            for citation in citations:
                print(
                    f"{citation['source_file']} | {citation['domain']} | "
                    f"p. {citation['page_number']} | {citation['score']}\n"
                    f"{citation['text']}\n"
                )
            return None
        if debug:
            for index, (payload, score) in enumerate(context_results, start=1):
                print(f"Chunk {index}:")
                print(f"  similarity_score: {score if score is not None else 'expanded'}")
                print(f"  source_file: {payload.get('source_file', 'unknown')}")
                if "domain" in payload:
                    print(f"  domain: [{payload['domain']}]")
                print(f"  page_number: {payload.get('page_number', '?')}")
                print(f"  text: {payload.get('text', '')}")

        context_parts = []
        sources = {}
        for payload, _score in context_results:
            filename = payload.get("source_file", "unknown")
            page_number = payload.get("page_number", "?")
            text = payload.get("text", "")
            index = len(context_parts) + 1
            sources[index] = (filename, page_number)
            context_parts.append(f"[{index}]\n{text}")
        context = "\n\n".join(context_parts)

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer strictly from the provided context. Do not invent facts "
                    "or use outside knowledge. Give detailed, natural-language "
                    "explanations rather than brief summaries. Extract and include "
                    "all relevant technical artifacts present in the chunks, including "
                    "Event IDs, hex codes, CLI commands, log fields, configuration "
                    "paths, and exact step-by-step workflows. Explain mechanics, "
                    "prerequisites, actions, and outcomes when supported. Organize "
                    "multi-part answers with useful headings such as Primary "
                    "Signals/Concepts, Technical Details & Artifacts, and Operational "
                    "Steps/Pivots when the context supports them. Cite every factual "
                    "claim inline using only the numeric chunk markers [1], [2], etc. "
                    "Those markers refer only to chunks in the current question. "
                    "Earlier dialogue is provided for follow-up context; it does not "
                    "contain source evidence. Use only markers present in the current "
                    "context and do not invent citations. If the current context does "
                    "not contain the answer, reply exactly: I don't know based on the "
                    "provided context."
                ),
            },
            *(history or []),
            {
                "role": "user",
                "content": f"Current context:\n{context}\n\nQuestion: {question}",
            },
        ]
        response_stream = ollama_client.chat(
            model=GENERATION_MODEL,
            messages=messages,
            think=args.think,
            options={"num_ctx": 12288, "temperature": 0.3},
            stream=True,
        )
        answer_parts = []
        for response_chunk in response_stream:
            content = response_chunk["message"]["content"]
            answer_parts.append(content)
            print(content, end="", flush=True)
        answer = "".join(answer_parts).strip()
        print("\n\nSources:")
        cited_indices = {
            int(index) for index in re.findall(r"\[(\d+)\]", answer)
        }
        listed_sources = set()
        for index, (filename, page_number) in sources.items():
            if index not in cited_indices:
                continue
            source = (filename, page_number)
            if source in listed_sources:
                continue
            listed_sources.add(source)
            matching_indices = [
                str(source_index)
                for source_index, source_details in sources.items()
                if source_details == source and source_index in cited_indices
            ]
            markers = ", ".join(f"[{source_index}]" for source_index in matching_indices)
            print(f"{markers} {filename}, p. {page_number}")
        if history is not None:
            interactive_followups[:] = prompt_followups(citations)
            for index, suggestion in enumerate(interactive_followups, start=1):
                print(f"[{index}] {suggestion}")
        if history is not None:
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )
            del history[:-6]
        if args.json:
            return make_json_result(
                args, question, selected_book, citations, answer, started_at
            )
        return None

    def answer_smart(question: str, debug: bool, history=None):
        import plan_queries

        started_at = time.monotonic()
        toc_books = plan_queries.load_domain_index(TOC_INDEX_PATH, args.domain)
        steps = plan_queries.generate_plan(
            ollama_client,
            question,
            args.domain,
            toc_books,
            model=GENERATION_MODEL,
            max_queries=4,
            num_ctx=24576,
        )
        print("Smart ToC plan:", file=sys.stderr)
        for step in steps:
            page_range = step["page_range"]
            page_text = f", pages {page_range[0]}-{page_range[1]}" if page_range else ""
            print(f"- {step['book']} / {step['chapter']}{page_text}: {step['rag_query']}", file=sys.stderr)

        catalog_books = {
            book["source_file"]: book
            for book in load_books(args.collection, args.domain)
        }
        citations = []
        seen = set()
        for step in steps:
            book = catalog_books.get(step["book"])
            if book is None:
                print(f"Warning: planned book {step['book']} is not in the query catalog; skipping it.", file=sys.stderr)
                continue
            planned_range = tuple(step["page_range"]) if step["page_range"] else None
            found = answer_question(
                step["rag_query"],
                debug,
                scope=(args.domain, book, planned_range),
                retrieval_only=True,
            )
            for citation in found:
                key = (
                    citation.get("source_file"),
                    citation.get("page_number"),
                    citation.get("chunk_index"),
                )
                if key not in seen:
                    seen.add(key)
                    citations.append(citation)

        bounded_citations = []
        evidence_chars = 0
        for citation in citations:
            if len(bounded_citations) >= MAX_CONTEXT_CHUNKS:
                break
            remaining = MAX_CONTEXT_CHARS - evidence_chars
            if remaining <= 0:
                break
            clipped = dict(citation)
            clipped["text"] = str(citation.get("text", ""))[:remaining]
            evidence_chars += len(clipped["text"])
            bounded_citations.append(clipped)
        citations = bounded_citations

        if not citations:
            answer = "I don't know based on the provided context."
        else:
            evidence = "\n\n".join(
                f"[{index}] {citation.get('source_file', 'unknown')}, "
                f"p. {citation.get('page_number', '?')}\n{citation.get('text', '')}"
                for index, citation in enumerate(citations, start=1)
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Answer only from the supplied retrieved evidence. Do not use outside knowledge. "
                        "Cite each factual claim with its evidence marker [1], [2], etc. If evidence is insufficient, "
                        "say exactly: I don't know based on the provided context."
                    ),
                },
                {"role": "user", "content": f"Goal: {question}\n\nRetrieved evidence:\n{evidence}"},
            ]
            answer_parts = []
            for response_chunk in ollama_client.chat(
                model=GENERATION_MODEL,
                messages=messages,
                think=args.think,
                options={"num_ctx": 12288, "temperature": 0.3},
                stream=True,
            ):
                content = response_chunk["message"]["content"]
                answer_parts.append(content)
                if not args.json:
                    print(content, end="", flush=True)
            answer = "".join(answer_parts).strip()
            if not args.json:
                cited_indices = {int(i) for i in re.findall(r"\[(\d+)\]", answer)}
                print("\n\nSources:")
                for index, citation in enumerate(citations, start=1):
                    if index in cited_indices:
                        print(
                            f"[{index}] {citation.get('source_file', 'unknown')}, "
                            f"p. {citation.get('page_number', '?')}"
                        )
        if history is not None:
            history.extend([
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ])
            del history[:-6]
        if args.json:
            return make_json_result(args, question, None, citations, answer, started_at)
        if history is not None:
            interactive_followups[:] = prompt_followups(citations)
            for index, suggestion in enumerate(interactive_followups, start=1):
                print(f"[{index}] {suggestion}")
        return None

    if args.question is not None:
        if args.smart:
            return answer_smart(args.question, args.debug)
        if args.json:
            return answer_question(args.question, False)
        answer_question(args.question, args.debug)
        return None

    debug = args.debug
    history: list[dict[str, str]] = []
    default_collection, default_domain, default_book = args.collection, args.domain, selected_book
    default_smart = args.smart
    while True:
        try:
            question = input("Ask> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if question.lower() in {"exit", "quit"}:
            return
        if question == "/debug":
            debug = not debug
            print(f"Debug {'on' if debug else 'off'}.")
            continue
        if question == "/clear":
            history.clear()
            print("Conversation history cleared.")
            continue
        if question.casefold() == "/reset":
            args.collection, args.domain = default_collection, default_domain
            selected_book, args.smart = default_book, default_smart
            print("Focus and Smart ToC mode reset.")
            continue
        if question.casefold() == "/smart":
            args.smart = not args.smart
            if args.smart and args.domain not in {"cyber", "ai_agents", "scripting"}:
                args.smart = False
                print("Use /focus to select a supported domain before enabling Smart ToC.")
            else:
                print(f"Smart ToC {'on' if args.smart else 'off'}.")
            continue
        if question.casefold() == "/focus":
            try:
                args.collection, args.domain, selected_book = prompt_interactive_scope(args.collection)
            except (EOFError, KeyboardInterrupt):
                print("\nFocus selection cancelled.")
                continue
            if selected_book and selected_book.get("_smart"):
                args.smart, selected_book = True, None
            print(f"Focus: {args.domain or 'all domains'} / {selected_book.get('source_file') if selected_book else 'all books'}.")
            continue
        if question.startswith("/refine "):
            goal = question[len("/refine "):].strip()
            domain = args.domain or (selected_book or {}).get("domain")
            if not goal or not domain:
                print("Usage: /refine <use-case or goal>; select a domain with /focus first.")
                continue
            try:
                index_data = json.loads(TOC_INDEX_PATH.read_text(encoding="utf-8"))
                toc_books = index_data.get("domains", {}).get(domain, []) if isinstance(index_data, dict) else []
                review_response = ollama_client.chat(
                    model=GENERATION_MODEL,
                    messages=[{"role": "user", "content": (
                        "Use this ToC data to make one targeted RAG prompt and exactly two "
                        "concrete use-case variations. Return three numbered lines.\n"
                        f"Goal: {goal}\nToC: {json.dumps(toc_books, ensure_ascii=False)}"
                    )}],
                    options={"num_ctx": 8192, "temperature": 0.2},
                )
                review = review_response["message"]["content"].strip()
            except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
                print(f"Could not refine from the ToC index: {error}")
                continue
            print(review)
            choice = input("[Enter to run / edit / cancel] ").strip().casefold()
            if choice == "cancel":
                continue
            if choice == "edit":
                goal = input("Edited prompt: ").strip()
            elif choice:
                print("Enter, edit, or cancel.")
                continue
            else:
                refined_lines = [
                    re.sub(r"^\s*\d+[.)]\s*", "", line).strip()
                    for line in review.splitlines() if line.strip()
                ]
                if refined_lines:
                    goal = refined_lines[0]
            question = goal
        elif question.isdigit() and 1 <= int(question) <= len(interactive_followups):
            question = interactive_followups[int(question) - 1]
        command, _, value = question.partition(" ")
        value = value.strip()
        if command == "/domain":
            if value:
                selected_domain = None if value.casefold() in {"none", "all"} else value
                if selected_domain not in (None, *QUERY_DOMAINS):
                    print(f"Choose one of {', '.join(QUERY_DOMAINS)}, or use /domain none.")
                    continue
                args.domain = selected_domain
            else:
                try:
                    args.domain = prompt_domain(args.collection)
                except (EOFError, KeyboardInterrupt):
                    print("\nDomain selection cancelled.")
                    continue
            if selected_book and args.domain and selected_book.get("domain") != args.domain:
                selected_book = None
                print("Book filter cleared because it is outside the selected domain.")
            print(f"Domain filter: {args.domain or 'all domains'}.")
            continue
        if command == "/book":
            scoped_books = load_books(args.collection, args.domain)
            if value.casefold() in {"none", "all"}:
                selected_book = None
            elif value:
                selected_book = resolve_book(value, scoped_books)
            else:
                try:
                    selected_book = prompt_book(args.collection, args.domain)
                except (EOFError, KeyboardInterrupt):
                    print("\nBook selection cancelled.")
                    continue
            print(
                f"Book filter: {selected_book['source_file']}."
                if selected_book else "Book filter cleared; searching all books in scope."
            )
            continue
        if not question:
            continue
        try:
            if args.prompt_review:
                reviewed = input(f"Prompt: {question}\n[Enter to run / edit / cancel] ").strip()
                if reviewed.casefold() == "cancel":
                    continue
                if reviewed.casefold() == "edit":
                    question = input("Edited prompt: ").strip()
                    if not question:
                        continue
            if args.smart:
                answer_smart(question, debug, history)
            else:
                answer_question(question, debug, history)
        except KeyboardInterrupt:
            print()
            return


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    json_requested = "--json" in argv
    parser = argparse.ArgumentParser(description="Ask the Librarian about your PDFs.")
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to answer from the indexed PDFs; omit to ask interactively",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print retrieved chunks and similarity scores (default: off)",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable model thinking for deeper reasoning (default: off)",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Qdrant collection to query (default: {COLLECTION_NAME})",
    )
    parser.add_argument(
        "--domain",
        choices=QUERY_DOMAINS,
        default=None,
        help="Restrict search to a domain (default: None)",
    )
    parser.add_argument(
        "--smart",
        action="store_true",
        help="Use Smart ToC Planning to narrow relevant books and chapters (requires --domain; default: off)",
    )
    parser.add_argument("--book", help="Alias or filename of a book to search (default: None)")
    parser.add_argument(
        "--list-books", action="store_true", help="List books and exit (default: off)"
    )
    parser.add_argument(
        "--window", type=int, default=0, help="Include nearby pages (default: 0)"
    )
    parser.add_argument(
        "--page-range",
        default=None,
        help="Restrict results to inclusive START:END pages (default: None)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit one JSON result object (default: off)"
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Skip chat generation and return retrieved chunks (default: off)",
    )
    parser.add_argument(
        "--manual", action="store_true",
        help="Start with the collection, domain, and book wizard (default: off)",
    )
    parser.add_argument(
        "--prompt-review", action="store_true",
        help="Review or edit each interactive prompt before retrieval (default: off)",
    )

    try:
        if json_requested:
            with redirect_stdout(sys.stderr):
                args = parser.parse_args(argv)
        else:
            args = parser.parse_args(argv)
    except SystemExit as error:
        if json_requested:
            print(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "error": {
                            "code": "argument_error",
                            "message": "Command-line arguments are invalid.",
                        },
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            return 1
        return int(error.code or 0)

    if args.smart and args.domain not in {"cyber", "ai_agents", "scripting"}:
        message = "--smart requires --domain cyber, ai_agents, or scripting"
        if args.json:
            print_json_error("argument_error", message)
            return 1
        parser.error(message)
    if args.smart and args.book:
        message = "--smart cannot be combined with --book"
        if args.json:
            print_json_error("argument_error", message)
            return 1
        parser.error(message)

    if args.page_range is not None:
        try:
            args.page_range = parse_page_range(args.page_range)
        except ValueError as error:
            if args.json:
                print_json_error("invalid_page_range", str(error))
                return 1
            parser.error(str(error))

    if args.json:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with redirect_stdout(sys.stderr):
                    result = _run_query(args)
            if result is None:
                raise RuntimeError("The query did not produce a result.")
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            return 0
        except Exception as error:
            print_json_error("runtime_error", str(error))
            return 1
        except SystemExit as error:
            print_json_error("runtime_error", f"Query exited with status {error.code}.")
            return 1

    try:
        _run_query(args)
    except ValueError as error:
        parser.error(str(error))
    return 0


def print_json_error(code: str, message: str) -> None:
    print(
        json.dumps(
            {
                "schema_version": "1.0",
                "error": {"code": code, "message": message},
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
