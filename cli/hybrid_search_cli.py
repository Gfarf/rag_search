import argparse
from lib.utils import min_max_normalization
from lib.hybrid_search import weighted_command, rrf_search_command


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
            rrf_search_command(args.query, args.k, args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
