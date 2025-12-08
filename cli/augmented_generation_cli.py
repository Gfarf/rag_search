import argparse
from lib.hybrid_search import rrf_search_command
from test_gemini import start_llm


def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize = subparsers.add_parser("summarize", help="Perform RAG with better summary")
    summarize.add_argument("query", type=str, help="Search query for RAG")
    summarize.add_argument('--limit', type=int, nargs='?', default=5, help="Tunable number of results")

    citations = subparsers.add_parser("citations", help="Perform RAG with better summary")
    citations.add_argument("query", type=str, help="Search query for RAG")
    citations.add_argument('--limit', type=int, nargs='?', default=5, help="Tunable number of results")

    questions = subparsers.add_parser("question", help="Perform RAG with better summary")
    questions.add_argument("question", type=str, help="Search query for RAG")
    questions.add_argument('--limit', type=int, nargs='?', default=5, help="Tunable number of results")


    args = parser.parse_args()

    match args.command:
        case "rag":
            formatted_results = intermediate_results(args.query, 5)
            print("RAG Response:")
            prompt = f"""Answer the question or provide information based on the provided documents. This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Query: {args.query}

Documents:
{formatted_results}

Provide a comprehensive answer that addresses the query:"""
            print(prompt)
            try:
                print(start_llm(prompt))
            except:
                print("llm maximum free use reached")

        case "summarize":
            formatted_results = intermediate_results(args.query, args.limit)
            print("RAG Response:")
            prompt = f"""
Provide information useful to this query by synthesizing information from multiple search results in detail.
The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
This should be tailored to Hoopla users. Hoopla is a movie streaming service.
Query: {args.query}
Search Results:
{formatted_results}
Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
"""
            try:
                print(start_llm(prompt))
            except:
                print("llm maximum free use reached")
                
        case "citations":
            formatted_results = intermediate_results(args.query, args.limit)
            print("RAG Response:")
            prompt = prompt = f"""Answer the question or provide information based on the provided documents.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

Query: {args.query}

Documents:
{formatted_results}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources using [1], [2], etc. format when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the documents, say "I don't have enough information"
- Be direct and informative

Answer:"""
            try:
                print(start_llm(prompt))
            except:
                print("llm maximum free use reached")

        case "question":
            formatted_results = intermediate_results(args.question, args.limit)
            print("RAG Response:")
            prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Question: {args.question}

Documents:
{formatted_results}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""
            try:
                print(start_llm(prompt))
            except:
                print("llm maximum free use reached")

        case _:
            parser.print_help()


def intermediate_results (query, limit):
        results = rrf_search_command(query, 60, limit)
        print("Search Results:")
        count = 0
        formatted_results = []
        for _, result in results.items():
            print("- ", result["document"]["title"])
            intermediario = [f"Rank {count}", result["document"]["title"], result["document"]["description"][:100]]
            count += 1
            formatted_results.append(intermediario)
        return formatted_results


if __name__ == "__main__":
    main()