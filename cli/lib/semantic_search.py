from sentence_transformers import SentenceTransformer
import numpy as np
from lib.utils import PROJECT_ROOT, load_movies
import os
import re

CACHE = os.path.join(PROJECT_ROOT, "cache")
CACHE_EMB = os.path.join(CACHE, "movie_embeddings.npy")
DEFAULT_LIMIT = 5

class SemanticSearch:

    def __init__(self, model_name = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = None
        self.documents = None
        self.document_map = {}

    def generate_embedding(self, text: str):
        if text == "" or text.isspace():
            raise ValueError("provided string has only whitspace")
        t = []
        t.append(text)
        embed = self.model.encode(t)
        return embed[0]

    def build_embeddings(self, documents: list[dict]) -> list:
        self.documents = documents
        reps = []
        for entry in self.documents:
            self.document_map[entry["id"]] = entry
            reps.append(f"{entry['title']}: {entry['description']}")
        self.embeddings = self.model.encode(reps, show_progress_bar = True)
        with open(CACHE_EMB, 'wb') as f:
            np.save(f, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents):
        self.documents = documents
        reps = []
        for entry in self.documents:
            self.document_map[entry["id"]] = entry
            reps.append(f"{entry['title']}: {entry['description']}")
        if os.path.exists(CACHE_EMB):
            self.embeddings = np.load(CACHE_EMB, 'r')  
            if len(self.embeddings) == len(self.documents):
                return self.embeddings
        return self.build_embeddings(documents)   
    
    def search(self, query: str, limit: int) -> list[dict]:
        if os.path.exists(CACHE_EMB):
            self.embeddings = np.load(CACHE_EMB, 'r')  
            if not len(self.embeddings) == len(self.documents):
                raise ValueError ("No embeddings loaded. Call `load_or_create_embeddings` first.") 
        else:
            raise ValueError ("No embeddings loaded. Call `load_or_create_embeddings` first.")
        emb_query = self.generate_embedding(query)
        compares = []
        for i, doc in enumerate(self.embeddings):
            diff = cosine_similarity(emb_query, doc)
            compares.append((diff, self.documents[i]))
        compares = sorted(compares, key=lambda x: x[0], reverse=True)
        res = []
        for i in range(limit):
            res.append({
                "score": compares[i][0], 
                "title":compares[i][1]["title"], 
                "description":compares[i][1]["description"] })
        return res

def verify_model():
    s = SemanticSearch()
    print(f"Model loaded: {s.model}")
    print(f"Max sequence length: {s.model.max_seq_length}")

def embed_text(text):
    s = SemanticSearch()
    embedding = s.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings():
    s = SemanticSearch()
    movies = load_movies()
    embeddings = s.load_or_create_embeddings(movies)
    print(f"Number of docs:   {len(movies)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def new_semantic_search() -> SemanticSearch:
    s = SemanticSearch()
    movies = load_movies()
    s.load_or_create_embeddings(movies)
    return s

def embed_query_text(query):
    s = SemanticSearch()
    embedding = s.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def fixed_size_chunking_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    chunks = []

    n_words = len(words)
    i = 0
    if overlap > chunk_size:
        overlap = chunk_size
    while i < n_words:
        if i == 0:
            chunk_words = words[i : i + chunk_size]
            chunks.append(" ".join(chunk_words))
            i += chunk_size
            continue
        chunk_words = words[i - overlap : i + chunk_size]
        chunks.append(" ".join(chunk_words))
        i += chunk_size

    return chunks

def semantic_chunking_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = text.strip()
    chunks = []
    if text == "":
        return chunks
    words = re.split(r"(?<=[.!?])\s+", text)

    n_words = len(words)
    if n_words == 1 and words[-1] not in (".!?"):
        chunks.append(text)
        return chunks
    i = 0
    if overlap > chunk_size:
        overlap = chunk_size
    while i < n_words:
        if i == 0:
            chunk_words = words[i : i + chunk_size]
            step = " ".join(chunk_words).strip()
            if not step == "":
                chunks.append(step)
                i += chunk_size
            continue
        chunk_words = words[i - overlap : i + chunk_size - overlap]
        step = " ".join(chunk_words).strip()
        if not step == "":
            chunks.append(step)
        i += chunk_size - overlap

    return chunks