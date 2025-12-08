import argparse
import itertools
import json
from sentence_transformers import CrossEncoder
from lib.utils import min_max_normalization
from lib.hybrid_search import weighted_command, rrf_search_command, print_rrf_search
from test_gemini import start_llm


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    norm_parser = subparsers.add_parser("normalize", help="normalize a list of floats")
    norm_parser.add_argument("numbers", nargs='+', type=float, help="floats to normalize")

    wsearch_parser = subparsers.add_parser("weighted-search", help="Search movies using hybrid")
    wsearch_parser.add_argument("query", type=str, help="Search query")
    wsearch_parser.add_argument('--limit', type=int, nargs='?', default=5, help="Tunable number of results")
    wsearch_parser.add_argument('--alpha', type=float, nargs='?', default=0.5, help="Tunable semantic-keyword mix")

    rrf_search_parser = subparsers.add_parser("rrf-search", help="Search movies using hybrid")
    rrf_search_parser.add_argument("query", type=str, help="Search query")
    rrf_search_parser.add_argument('--limit', type=int, nargs='?', default=5, help="Tunable number of results")
    rrf_search_parser.add_argument('--k', type=int, nargs='?', default=60, help="Tunable parameter k in rrf weight")
    rrf_search_parser.add_argument("--enhance",type=str,choices=["spell", "rewrite","expand"],help="Query enhancement method")
    rrf_search_parser.add_argument("--rerank-method",type=str,choices=["individual", "batch", "cross_encoder"],help="Results enhancement method")
    rrf_search_parser.add_argument("--evaluate",action='store_true',help="Query evaluation by LLM")

    args = parser.parse_args()

    match args.command:
        case "normalize":
            res = min_max_normalization(args.numbers)
            if not len(res) == 0:
                for score in res:
                    print(f"* {score:.4f}") 
        case "weighted-search":
            weighted_command(args.query, args.limit, args.alpha)
        case "rrf-search":
            query = args.query
            match args.enhance:
                case "spell":
                    res = start_llm(f"""Fix any spelling errors in this movie search query.

                    Only correct obvious typos. Don't change correctly spelled words.

                    Query: "{query}"

                    If no errors, return the original query.
                    Corrected:""")
                    print(f"Enhanced query ({args.enhance}): '{query}' -> '{res}'\n")
                    query = res
                case "rewrite":
                    res = start_llm(f"""Rewrite this movie search query to be more specific and searchable.

                        Original: "{query}"

                        Consider:
                        - Common movie knowledge (famous actors, popular films)
                        - Genre conventions (horror = scary, animation = cartoon)
                        - Keep it concise (under 10 words)
                        - It should be a google style search query that's very specific
                        - Don't use boolean logic

                        Examples:

                        - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
                        - "movie about bear in london with marmalade" -> "Paddington London marmalade"
                        - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

                        Rewritten query:""")
                    print(f"Enhanced query ({args.enhance}): '{query}' -> '{res}'\n")
                    query = res                   
                case "expand":
                    res = start_llm(f"""Expand this movie search query with related terms.

                        Add synonyms and related concepts that might appear in movie descriptions.
                        Keep expansions relevant and focused.
                        This will be appended to the original query.
                        doc_list_str
                        Examples:

                        - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
                        - "action movie with bear" -> "action thriller bear chase fight adventure"
                        - "comedy with bear" -> "comedy funny bear humor lighthearted"

                        Query: "{query}"
                        """)
                    print(f"Enhanced query ({args.enhance}): '{query}' -> '{res}'\n")
                    query = res
            

            match args.rerank_method:
                case "individual":
                    results = rrf_search_command(query, args.k, args.limit * 5)
                    print(f"""
Original results: {print_rrf_search(results)}

Individual rerank results:
""")
                    for _, result in results.items():
                        doc = result["document"]
                        res = start_llm(f"""Rate how well this movie matches the search query.

                        Query: "{query}"
                        Movie: {doc.get("title", "")} - {doc.get("description", "")}

                        Consider:
                        - Direct relevance to query
                        - User intent (what they're looking for)
                        - Content appropriateness

                        Rate 0-10 (10 = perfect match).
                        Give me ONLY the number in your response, no other text or explanation.

                        Score:""")
                        result["llm_score"] = int(res)
                    results = dict(sorted(results.items(), key=lambda x: x[1]["llm_score"], reverse=True))
                    results = dict(itertools.islice(results.items(), args.limit))
                    printed_results = print_rrf_search(results)
                case "batch":
                    intermediate_results = rrf_search_command(query, args.k, args.limit * 5)
                    print(f"""
Original results: {print_rrf_search(intermediate_results)}
Batch rerank results:
""")
                    res = start_llm(f"""Rank these movies by relevance to the search query.

                        Query: "{query}"

                        Movies:
                        {intermediate_results}

                        Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else. For example:

                        [75, 12, 34, 2, 1]
                        """)
                    parsed = json.loads(res.strip("`json"))
                    parsed = sorted(parsed, reverse = True)
                    final = parsed[:args.limit]
                    results = {}
                    for movie_id in final:
                        results[movie_id] = intermediate_results[movie_id]
                    printed_results = print_rrf_search(results)
                case "cross_encoder":
                    intermediate_results = rrf_search_command(query, args.k, args.limit * 5)
                    print(f"""
Original results: {print_rrf_search(intermediate_results)}

Cross Encoder rerank results:
""")
                    pairs = []
                    for _, idoc in intermediate_results.items():
                        doc = idoc["document"]
                        pairs.append([query, f"{doc.get('title', '')} - {doc.get('description', '')}"])
                    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
                    scores = cross_encoder.predict(pairs)
                    for i, doc in enumerate(pairs):
                        doc.append(f"score: {scores[i]}")
                    pairs = pairs[:args.limit]
                    for i, pair in enumerate(pairs):
                        print(f"{i+1}. {pair[1][:150]}")
                        print(f"Score: {pair[2]}")
                        print()
                case _:
                    results = rrf_search_command(query, args.k, args.limit)
                    printed_results = print_rrf_search(results)
            if args.evaluate:
                joined_results = []
                for l in printed_results:
                    joined_results.append("-".join(l))
                final_results = chr(10).join(joined_results)
                res = start_llm(f"""Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{final_results}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers out than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

[2, 0, 3, 2, 0, 1]""")
                parsed = json.loads(res.strip("`json"))
                count = 0
                for _, doc in results.items():
                    doc["llm_evaluation"] = parsed[count]
                    print(f"{count+1}. {doc["document"]["title"]}: {doc["llm_evaluation"]}/3")
                    count += 1
                                                                
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
