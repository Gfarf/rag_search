from lib.semantic_search import SemanticSearch, semantic_chunking_with_overlap, CACHE, cosine_similarity
from lib.utils import load_movies
import os
import json
import numpy as np

CHUNK_EMBEDDINGS_PATH = os.path.join(CACHE, "chunk_embeddings.npy")
CHUNK_METADATA_PATH = os.path.join(CACHE, "chunk_metadata.json")
SCORE_PRECISION = 4


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {}
        for entry in self.documents:
            self.document_map[entry["id"]] = entry
        all_chunks = []
        chunk_metadata = []

        for idx, doc in enumerate(documents):
            text = doc.get("description", "")
            if not text.strip():
                continue

            chunks = semantic_chunking_with_overlap(
                text,
                4,
                1,
            )

            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_metadata.append(
                    {"movie_idx": idx, "chunk_idx": i, "total_chunks": len(chunks)}
                )

        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata

        os.makedirs(os.path.dirname(CHUNK_EMBEDDINGS_PATH), exist_ok=True)
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)
        with open(CHUNK_METADATA_PATH, "w") as f:
            json.dump(
                {"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2
            )

        return self.chunk_embeddings
    
    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        for doc in documents:
            self.document_map[doc["id"]] = doc

        if os.path.exists(CHUNK_EMBEDDINGS_PATH) and os.path.exists(
            CHUNK_METADATA_PATH
        ):
            self.chunk_embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
            with open(CHUNK_METADATA_PATH, "r") as f:
                data = json.load(f)
                self.chunk_metadata = data["chunks"]
            return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)
    
    def search_chunks(self, query: str, limit: int = 10):
        emb_query = self.generate_embedding(query)
        chunk_scores = []
        for i, chunk in enumerate(self.chunk_embeddings):
            score = cosine_similarity(emb_query, chunk)
            movie_idx = str(self.chunk_metadata[i]["movie_idx"])
            chunk_dict = {"chunk_idx":i, "movie_idx":movie_idx, "score":score}
            chunk_scores.append(chunk_dict)
        idx_to_score = {}
        for i, chunk_score in enumerate(chunk_scores):
            if not chunk_score["movie_idx"] in idx_to_score:
                idx_to_score[chunk_score["movie_idx"]]=chunk_score["score"]
                continue
            if idx_to_score[chunk_score["movie_idx"]] < chunk_score["score"]:
                idx_to_score[chunk_score["movie_idx"]]=chunk_score["score"]
        idx_to_score_list = sorted(idx_to_score.items(), key=lambda x: x[1], reverse=True)
        filtered = idx_to_score_list[:limit]
        res = []
        for i, smovie in enumerate(filtered):
            idx = int(smovie[0])
            id = self.documents[idx]["id"]
            title = self.documents[idx]["title"]
            doc = self.documents[idx]["description"][:100]
            score = round(smovie[1], SCORE_PRECISION)
            metadata = {}
            mini_res = {
            "id":id,
            "title":title,
            "document":doc,
            "score":score,
            "metadata":metadata
            }
            res.append(mini_res)
        return res

def search_chunked_command(query: str, limit: int = 5):
    c = ChunkedSemanticSearch()
    movies = load_movies()
    c.load_or_create_chunk_embeddings(movies)
    results = c.search_chunks(query, limit)
    for i, res in enumerate(results):
        print(f"\n{i+1}. {res["title"]} (score: {res["score"]:.4f})")
        print(f"   {res["document"]}...")

