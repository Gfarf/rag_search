#!/usr/bin/env python3

import argparse
import lib.semantic_search as ss
from lib.chunked_embedding import ChunkedSemanticSearch, search_chunked_command

CHUNK_LIMIT = 200
CHUNK_SIZE = 4

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify model and model lenght")

    emb_parser = subparsers.add_parser("embed_text", help="embed text given")
    emb_parser.add_argument("text", type=str, help="text to embbed")

    subparsers.add_parser("verify_embeddings", help="verify if there are embeddings saved, or save them")

    emq_parser = subparsers.add_parser("embedquery", help="embed text given")
    emq_parser.add_argument("text", type=str, help="text to embbed")

    search_parser = subparsers.add_parser("search", help="Search movies using semantic")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument('--limit', type=int, nargs='?', default=ss.DEFAULT_LIMIT, help="Tunable number of results")

    chunk_parser = subparsers.add_parser("chunk", help="chunk text")
    chunk_parser.add_argument("text", type=str, help="Text to be chunked")
    chunk_parser.add_argument("--chunk-size", type=int, nargs='?', default=CHUNK_LIMIT, help="Tunable chunk size")
    chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="Tunable overlap size")

    semantic_chunk_parser = subparsers.add_parser("semantic_chunk", help="chunk text")
    semantic_chunk_parser.add_argument("text", type=str, help="Text to be chunked")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, nargs='?', default=CHUNK_SIZE, help="Tunable max chunk size")
    semantic_chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="Tunable overlap size")

    subparsers.add_parser("embed_chunks", help="chunk embedding")

    search_chunk_parser = subparsers.add_parser("search_chunked", help="search in chunked text")
    search_chunk_parser.add_argument("query", type=str, help="Query that is beeing looked for")
    search_chunk_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Tunable limit size")

    args = parser.parse_args()

    match args.command:
        case "verify":
            ss.verify_model()
        case "embed_text":
            ss.embed_text(args.text)
        case "verify_embeddings":
            ss.verify_embeddings()
        case "embedquery":
            ss.embed_query_text(args.text)
        case "search":
            s = ss.new_semantic_search()
            res = s.search(args.query, args.limit)
            for i, item in enumerate(res):
                print(f"{i+1} {item["title"]} (score: {item["score"]:.4f})")
                print(item["description"][:60], "...")
        case "chunk":
            print(f"Chunking {len(args.text)} characters")
            res = ss.fixed_size_chunking_with_overlap(args.text, args.chunk_size, args.overlap)
            for i, chunk in enumerate(res):
                print(f"{i+1}. {chunk}")
        case "semantic_chunk":
            print(f"Semantically chunking {len(args.text)} characters")
            res = ss.semantic_chunking_with_overlap(args.text, args.max_chunk_size, args.overlap)
            if len(res) == 0:
                print("1.")
            for i, chunk in enumerate(res):
                print(f"{i+1}. {chunk}")
        case "embed_chunks":
            text = ss.load_movies()
            c = ChunkedSemanticSearch()
            embeddings = c.load_or_create_chunk_embeddings(text)
            print(f"Generated {len(embeddings)} chunked embeddings")
        case "search_chunked":
            search_chunked_command(args.query, args.limit)
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()