import os
import itertools

from .inverted_search import InvertedIndex
from .chunked_embedding import ChunkedSemanticSearch
from lib.utils import min_max_normalization, load_movies


class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()
        self.idx.load()

    def _bm25_search(self, query, limit):
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query, alpha=0.5, limit=5):
        bm25_list = self._bm25_search(query, limit*500)
        chunks_list = self.semantic_search.search_chunks(query, limit*500)
        bm25scores = min_max_normalization([l[2] for l in bm25_list])
        chunks_scores = min_max_normalization([d["score"] for d in chunks_list])
        final = {}
        for i, _ in enumerate(bm25_list):
            keyword_id = bm25_list[i][0]
            chunk_id = chunks_list[i]["id"]
            if keyword_id in final:
                final[keyword_id]["key_score"]=bm25scores[i]
            elif chunk_id in final:
                final[chunk_id]["chunk_score"]=chunks_scores[i]
            else:
                final[keyword_id]={"document":self.idx.docmap[keyword_id], "key_score":bm25scores[i], "chunk_score":0}
                final[chunk_id]={"document":self.idx.docmap[chunk_id], "chunk_score":chunks_scores[i], "key_score":0}
        for _, mapped_doc in final.items():
            mapped_doc["hybrid_score"] = mapped_doc["key_score"] * alpha + mapped_doc["chunk_score"] * (1 - alpha)    
        res = dict(sorted(final.items(), key=lambda x: x[1]["hybrid_score"], reverse=True))
        return dict(itertools.islice(res.items(), limit))

    def rrf_search(self, query, k, limit=10):
        bm25_list = self._bm25_search(query, limit*500)
        chunks_list = self.semantic_search.search_chunks(query, limit*500)
        bm25ranks = [i+1 for i, _ in enumerate(bm25_list)]
        chunks_ranks = [i+1 for i, _ in enumerate(chunks_list)]
        final = {}
        for i, _ in enumerate(bm25_list):
            keyword_id = bm25_list[i][0]
            chunk_id = chunks_list[i]["id"]
            if keyword_id in final:
                final[keyword_id]["key_rank"]=bm25ranks[i]
            elif chunk_id in final:
                final[chunk_id]["chunk_rank"]=chunks_ranks[i]
            else:
                final[keyword_id]={"document":self.idx.docmap[keyword_id], "key_rank":bm25ranks[i], "chunk_rank":0}
                final[chunk_id]={"document":self.idx.docmap[chunk_id], "chunk_rank":chunks_ranks[i], "key_rank":0}
        for _, doc in final.items():
            if doc["chunk_rank"] == 0:
                doc["rrf_score"] = rrf_score(doc["key_rank"], k)
            elif doc["key_rank"] == 0:
                doc["rrf_score"] = rrf_score(doc["chunk_rank"], k)
            else:
                doc["rrf_score"] = rrf_score(doc["chunk_rank"], k) + rrf_score(doc["key_rank"], k)
        res = dict(sorted(final.items(), key=lambda x: x[1]["rrf_score"], reverse=True))
        return dict(itertools.islice(res.items(), limit))        
 

def weighted_command(query:str, limit: int, alpha:float):
    h = HybridSearch(load_movies())
    res = h.weighted_search(query, alpha, limit)
    for _, item in res.items():
        print(item["document"]["title"])
        print(f"Hybrid Score: {item["hybrid_score"]:.3f}")
        print(f"BM25: {item["key_score"]:.3f}, Semantic: {item["chunk_score"]:.3f}")
        print(item["document"]["description"][:100])
        
def rrf_search_command(query, k, limit):
    h = HybridSearch(load_movies())
    return h.rrf_search(query, k, limit)

def print_rrf_search(res):      
    count = 1
    volta = []
    for _, item in res.items():
        print(f'{count}. {item["document"]["title"]}')
        print(f"RRF Score: {item["rrf_score"]:.3f}")
        print(f"BM25 RANK: {item["key_rank"]:.3f}, Semantic RANK: {item["chunk_rank"]:.3f}")
        print(f"LLM Score: {item.get("llm_score", "")}")
        print(item["document"]["description"][:100])
        print()
        intermediario = [f"Rank {count}", item["document"]["title"], item["document"]["description"][:100]]
        count += 1
        volta.append(intermediario)
        
    return volta

def rrf_score(rank, k=60):
    return 1 / (k + rank)