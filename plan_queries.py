"""Plan focused local RAG lookups from a domain-scoped table of contents."""

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import sys
import time



DOMAINS = ("cyber", "ai_agents", "scripting")
DEFAULT_MODEL = "qwen3:14b"
DEFAULT_NUM_CTX = 24576


def load_dotenv(path):
    """Load the project environment using python-dotenv, as query.py does."""
    from dotenv import load_dotenv as dotenv_load

    dotenv_load(path)


def compact_books(books):
    """Keep only the ToC fields needed to ground a query plan."""
    result = []
    for book in books:
        if not isinstance(book, dict) or not isinstance(book.get("source_file"), str):
            continue
        chapters = book.get("chapters", [])
        if not isinstance(chapters, list):
            chapters = []
        result.append({
            "source_file": book["source_file"],
            "page_count": book.get("page_count", 0),
            "has_toc": bool(book.get("has_toc", False)),
            "chapters": [
                {key: chapter.get(key) for key in ("title", "start_page", "end_page")}
                for chapter in chapters if isinstance(chapter, dict)
            ],
        })
    return result


def response_schema(max_queries, books):
    """Return a strict JSON schema that constrains steps and known books."""
    return {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": max_queries,
                "items": {
                    "type": "object",
                    "properties": {
                        "book": {"type": "string", "enum": [b["source_file"] for b in books]},
                        "chapter": {"type": "string"},
                        "page_range": {
                            "anyOf": [
                                {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                                {"type": "null"},
                            ]
                        },
                        "rag_query": {"type": "string"},
                        "rationale": {"type": "string"},
                    },
                    "required": ["book", "chapter", "page_range", "rag_query", "rationale"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["steps"],
        "additionalProperties": False,
    }


def shortlist_schema():
    """Schema for stage one: select source files from the known domain list."""
    return {
        "type": "object",
        "properties": {
            "books": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["books"],
        "additionalProperties": False,
    }


def make_parser():
    parser = argparse.ArgumentParser(description="Plan grounded local RAG queries.")
    parser.add_argument("goal", help="Objective or multi-part question to plan lookups for")
    parser.add_argument("--domain", required=True, choices=DOMAINS, help="Domain slice to plan against (required)")
    parser.add_argument("--toc-index", default="toc_index.json", help="ToC index path (default: toc_index.json)")
    parser.add_argument("--max-queries", type=int, default=4, help="Maximum planned queries, from 1 to 8 (default: 4)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Local Ollama planner model (default: {DEFAULT_MODEL})")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help=f"Ollama context window in tokens for planning and synthesis (default: {DEFAULT_NUM_CTX})")
    parser.add_argument("--ollama-url", default=None, help="Ollama host (default: OLLAMA_URL, then OLLAMA_HOST, then http://localhost:11434)")
    parser.add_argument("--execute", action="store_true", help="Run planned queries using query.py retrieval only (default: off)")
    parser.add_argument("--synthesize", action="store_true", help="Synthesize grounded citations after execution (default: off)")
    parser.add_argument("--json", action="store_true", help="Emit one JSON object to stdout (default: off)")
    return parser


def load_domain_index(path, domain):
    with open(path, encoding="utf-8") as index_file:
        index = json.load(index_file)
    domains = index.get("domains") if isinstance(index, dict) else None
    books = domains.get(domain) if isinstance(domains, dict) else None
    if not isinstance(books, list):
        raise ValueError(f"ToC index has no book list for domain {domain!r}")
    return compact_books(books)


def resolve_ollama_host(explicit_url=None):
    """Resolve the Ollama host in CLI, URL env, host env, default order."""
    return (
        explicit_url
        or os.getenv("OLLAMA_URL")
        or os.getenv("OLLAMA_HOST")
        or "http://localhost:11434"
    )


def create_ollama_client(host=None):
    """Create an Ollama client with query.py-compatible API key headers."""
    import ollama

    api_key = os.getenv("OLLAMA_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return ollama.Client(host=host or resolve_ollama_host(), headers=headers)


def call_ollama(client, model, messages, num_ctx, output_format=None):
    options = {"temperature": 0, "num_ctx": num_ctx}
    chat_kwargs = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": options,
    }
    if output_format is None:
        chat_kwargs["think"] = False
    else:
        chat_kwargs["format"] = output_format
    response = client.chat(**chat_kwargs)
    message = response.get("message", {}) if isinstance(response, dict) else getattr(response, "message", {})
    content = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
    if not isinstance(content, str):
        raise ValueError("Ollama response message.content must be a string")
    return content


def format_toc_index(books):
    """Format all books and chapters as a compact line-oriented prompt index."""
    lines = []
    for book in books:
        lines.append(
            f"BOOK: {book['source_file']} (pages={book['page_count']}, has_toc={book['has_toc']})"
        )
        for chapter in book["chapters"]:
            lines.append(
                f"- [{chapter['start_page']}-{chapter['end_page']}] {chapter['title']}"
            )
    return "\n".join(lines)


def shortlist_messages(goal, domain, books):
    book_rows = "\n".join(
        f"- {book['source_file']} | pages={book['page_count']} | has_toc={book['has_toc']}"
        for book in books
    )
    return [
        {
            "role": "system",
            "content": "Select only books directly relevant to the user's goal. Ignore unrelated books. Choose one or two books only, using filenames from the supplied list.",
        },
        {
            "role": "user",
            "content": (
                f"Goal: {goal}\nSelect 1-2 relevant books from the {domain} domain. "
                "Return JSON with one field, books, containing the selected source_file strings.\n"
                f"Books:\n{book_rows}"
            ),
        },
    ]


def narrow_chapters_for_prompt(goal, books, max_chars=4600):
    """Keep goal-relevant chapter headings within a compact prompt budget."""
    narrowed = [dict(book, chapters=[]) for book in books]
    chapter_candidates = []
    goal_words = set(re.findall(r"[a-z0-9]{3,}", goal.casefold()))
    used_chars = sum(
        len(f"BOOK: {book['source_file']} (pages={book['page_count']}, has_toc={book['has_toc']})\n")
        for book in books
    )
    for book_index, book in enumerate(books):
        for chapter_index, chapter in enumerate(book["chapters"]):
            title = chapter["title"]
            title_words = set(re.findall(r"[a-z0-9]{3,}", title.casefold()))
            score = len(goal_words & title_words)
            row_size = len(f"- [{chapter['start_page']}-{chapter['end_page']}] {title}\n")
            chapter_candidates.append((score, -book_index, -chapter_index, book_index, chapter, row_size))

    chapter_candidates.sort(reverse=True)
    selected = []
    selected_keys = set()
    best_by_book = {}
    for candidate in chapter_candidates:
        _score, _bi, _ci, book_index, _chapter, _row_size = candidate
        best_by_book.setdefault(book_index, candidate)
    # Preserve at least one heading from each selected book where possible.
    for book_index in range(len(books)):
        candidate = best_by_book.get(book_index)
        if candidate is None:
            continue
        _score, neg_book_index, neg_chapter_index, _book_index, chapter, row_size = candidate
        if used_chars + row_size <= max_chars:
            used_chars += row_size
            selected.append((book_index, chapter))
            selected_keys.add((-neg_book_index, -neg_chapter_index))
    for _score, _bi, _ci, book_index, chapter, row_size in chapter_candidates:
        if (-_bi, -_ci) in selected_keys:
            continue
        if used_chars + row_size > max_chars:
            continue
        used_chars += row_size
        selected.append((book_index, chapter))
    for book_index, chapter in selected:
        narrowed[book_index]["chapters"].append(chapter)
    return narrowed


def chapter_plan_messages(goal, domain, books, max_queries):
    prompt_books = narrow_chapters_for_prompt(goal, books)
    prompt = (
        f"Plan up to {max_queries} focused retrieval queries for this objective: {goal!r}.\n"
        f"Select ONLY books and chapters directly relevant to the user's goal; ignore unrelated books in the {domain} domain. "
        "Use only books and chapter titles listed in this ToC. For books with has_toc=false, "
        "use chapter 'Full Book' and page_range null. For other books use a listed chapter and its real page span when useful. "
        "Return only JSON with the exact fields: top-level steps; each step has book, chapter, page_range, rag_query, rationale. "
        "page_range must be [start, end] or null; rationale must be one brief sentence.\n"
        "Compact domain ToC:\n" + format_toc_index(prompt_books)
    )
    return [
        {"role": "system", "content": "You plan grounded retrieval queries. Select ONLY books and chapters directly relevant to the user's goal, ignoring unrelated books in the domain. Never invent books, chapters, or pages."},
        {"role": "user", "content": prompt},
    ]


def keyword_fallback(goal, books, limit=2):
    """Select the books with greatest lexical overlap when stage one is empty."""
    words = set(re.findall(r"[a-z0-9]{3,}", goal.casefold()))
    scored = []
    for index, book in enumerate(books):
        titles = [Path(book["source_file"]).stem]
        titles.extend(chapter["title"] for chapter in book["chapters"])
        book_words = set(re.findall(r"[a-z0-9]{3,}", " ".join(titles).casefold()))
        score = len(words & book_words)
        if score:
            scored.append((score, -index, book))
    if not scored:
        return []
    scored.sort(reverse=True, key=lambda item: (item[0], item[1]))
    return [book for _score, _index, book in scored[:limit]]


def generate_plan(client, goal, domain, books, model=DEFAULT_MODEL, max_queries=4, num_ctx=DEFAULT_NUM_CTX):
    """Run book-shortlist and chapter-plan stages against a selected domain."""
    if not books:
        return []
    shortlist_content = call_ollama(
        client, model, shortlist_messages(goal, domain, books), num_ctx, shortlist_schema()
    )
    shortlist_result = json.loads(shortlist_content)
    allowed = {book["source_file"]: book for book in books}
    requested = shortlist_result.get("books", []) if isinstance(shortlist_result, dict) else []
    shortlisted = []
    for filename in requested:
        if filename in allowed and filename not in {book["source_file"] for book in shortlisted}:
            shortlisted.append(allowed[filename])
        if len(shortlisted) == 2:
            break
    if not shortlisted:
        shortlisted = keyword_fallback(goal, books)
    if not shortlisted:
        return []

    prompt_books = narrow_chapters_for_prompt(goal, shortlisted)
    plan_content = call_ollama(
        client,
        model,
        chapter_plan_messages(goal, domain, prompt_books, max_queries),
        num_ctx,
        response_schema(max_queries, prompt_books),
    )
    raw_plan = json.loads(plan_content)
    raw_steps = raw_plan.get("steps", []) if isinstance(raw_plan, dict) else []
    steps = validate_steps(raw_steps, prompt_books, max_queries)
    if isinstance(raw_steps, list) and len(steps) < len(raw_steps):
        print(
            f"Warning: plan validation dropped {len(raw_steps) - len(steps)} of "
            f"{len(raw_steps)} raw step(s).",
            file=sys.stderr,
        )
    return steps


def validate_steps(steps, books, max_queries):
    """Drop unknown books and canonicalize chapters and page spans."""
    book_map = {book["source_file"]: book for book in books}
    validated = []
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, dict) or step.get("book") not in book_map:
            continue
        book = book_map[step["book"]]
        has_toc = book["has_toc"]
        chapter = step.get("chapter")
        if not has_toc:
            chapter = "Full Book"
            page_range = None
        else:
            titles = {c.get("title"): c for c in book["chapters"] if isinstance(c.get("title"), str)}
            canonical = next((title for title in titles if isinstance(chapter, str) and title.casefold() == chapter.casefold()), None)
            if canonical is None:
                continue
            chapter = canonical
            page_range = step.get("page_range")
            if page_range is not None:
                if not isinstance(page_range, list) or len(page_range) != 2 or any(not isinstance(p, int) or isinstance(p, bool) for p in page_range):
                    page_range = [titles[canonical].get("start_page", 1), titles[canonical].get("end_page", 1)]
                start, end = page_range
                if start > end:
                    start, end = end, start
                page_count = max(1, book["page_count"] if isinstance(book["page_count"], int) else 1)
                page_range = [min(max(start, 1), page_count), min(max(end, 1), page_count)]
                if page_range[0] > page_range[1]:
                    page_range[0] = page_range[1]
        validated.append({
            "book": step["book"],
            "chapter": chapter,
            "page_range": page_range,
            "rag_query": step.get("rag_query", ""),
            "rationale": step.get("rationale", ""),
        })
        if len(validated) >= max_queries:
            break
    return validated


def retrieve_step(step, domain):
    """Run one query.py retrieval and return its JSON citations."""
    import query

    argv = ["--json", "--retrieve-only", "--domain", domain, "--book", step["book"]]
    if step["page_range"] is not None:
        argv.extend(["--page-range", f"{step['page_range'][0]}:{step['page_range'][1]}"])
    argv.append(step["rag_query"])
    output = io.StringIO()
    with redirect_stdout(output):
        status = query.main(argv)
    if status != 0:
        raise RuntimeError("query.py retrieval failed")
    result = json.loads(output.getvalue())
    citations = result.get("citations", [])
    return citations if isinstance(citations, list) else []


def citation_context(citations):
    rows = []
    for citation in citations:
        source = citation.get("source_file", "unknown")
        page = citation.get("page_number", "?")
        text = citation.get("text", "")
        rows.append(f"[{source}, p. {page}] {text}")
    return "\n".join(rows)


def build_result(goal, domain, model, steps, executed, answer, started_at):
    total_citations = sum(len(step.get("citations", [])) for step in steps)
    return {
        "schema_version": "1.0",
        "goal": goal,
        "domain": domain,
        "executed": executed,
        "steps": steps,
        "answer": answer,
        "meta": {
            "planner_model": model,
            "step_count": len(steps),
            "total_citations": total_citations,
            "latency_ms": int((time.monotonic() - started_at) * 1000),
        },
    }


def main(argv=None):
    started_at = time.monotonic()
    parser = make_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.max_queries <= 8:
        parser.error("--max-queries must be between 1 and 8")
    try:
        load_dotenv(Path(__file__).parent / ".env")
        ollama_host = resolve_ollama_host(args.ollama_url)
        ollama_client = create_ollama_client(ollama_host)
        books = load_domain_index(args.toc_index, args.domain)
        steps = generate_plan(
            ollama_client,
            args.goal,
            args.domain,
            books,
            model=args.model,
            max_queries=args.max_queries,
            num_ctx=args.num_ctx,
        )
        for step in steps:
            step["citations"] = retrieve_step(step, args.domain) if args.execute else []
        answer = None
        if args.execute and args.synthesize:
            citations = [citation for step in steps for citation in step["citations"]]
            if citations:
                answer = call_ollama(
                    ollama_client,
                    args.model,
                    [
                        {"role": "system", "content": "Answer the goal using only the supplied evidence. Cite every factual claim as [source_file, p. X]."},
                        {"role": "user", "content": f"Goal: {args.goal}\nEvidence:\n{citation_context(citations)}"},
                    ],
                    args.num_ctx,
                )
        result = build_result(args.goal, args.domain, args.model, steps, args.execute, answer, started_at)
        if args.json:
            print(json.dumps(result, ensure_ascii=False))
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError, RuntimeError) as error:
        if args.json:
            print(json.dumps({"schema_version": "1.0", "error": str(error)}))
        else:
            print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
