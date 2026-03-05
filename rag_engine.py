import os
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

DB_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_notes"

def get_chroma_client():
    return chromadb.PersistentClient(path=DB_DIR)

_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    try:
        # Try offline first — works if model was previously downloaded to cache
        _embedding_model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        # First time run: download and cache the model
        _embedding_model = SentenceTransformer(model_name)
    return _embedding_model


def process_and_store(pages_dict):
    """
    Chunks extracted text and stores it in ChromaDB with page number metadata.
    Smaller chunks = more precise retrieval matches.
    pages_dict: {page_num: "text"}
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=60,
        separators=["\n\n", "\n", ". ", ", ", " ", ""]
    )
    
    docs = []
    metadatas = []
    ids = []
    
    chunk_id = 0
    for page_num, text in pages_dict.items():
        if not text.strip():
            continue
        chunks = text_splitter.split_text(text)
        for chunk in chunks:
            docs.append(chunk)
            metadatas.append({"page": page_num})
            ids.append(f"chunk_{chunk_id}")
            chunk_id += 1

    if not docs:
        return 0

    # 2. Embeddings setup
    # Explicitly calculate embeddings using SentenceTransformer for total offline control
    embedding_model = get_embedding_model()
    embeddings = embedding_model.encode(docs).tolist()

    # 3. Store in ChromaDB
    client = get_chroma_client()
    # Get or create collection using Cosine similarity
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    
    # We wipe the old data and insert new to maintain state per-pdf
    # In a real app we might want a UI button to "Clear DB", 
    # but overwriting/resetting before inserting a fresh PDF makes it clean.
    try:
        client.delete_collection(name=COLLECTION_NAME)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
    except Exception:
        pass
    
    collection.add(
        documents=docs,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    return len(docs)

def query_database(query, n_results=3):
    """
    Queries ChromaDB and returns top contexts and metadata.
    Returns: list of dicts: [{'text': "...", 'page': X, 'confidence': Y}, ...]
    """
    client = get_chroma_client()
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception:
        return []

    embedding_model = get_embedding_model()
    query_embedding = embedding_model.encode([query]).tolist()[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )
    
    formatted_results = []
    if results["documents"] and len(results["documents"][0]) > 0:
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0] 
        
        for doc, meta, distance in zip(docs, metas, distances):
            # calculate confidence score: max(0, 100 - (distance * 100))
            confidence = max(0, 100 - (distance * 100))
            
            formatted_results.append({
                "text": doc,
                "page": meta.get("page", "Unknown"),
                "confidence": round(confidence, 1)
            })

    return formatted_results

def reset_database():
    """Wipes the database for a new study session."""
    client = get_chroma_client()
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass


def search_ocr_text(pages_dict, query, max_results=8):
    """
    Direct substring/keyword search across raw OCR text.
    Separate from the semantic RAG search — useful for exact word lookups.
    Returns: list of {page, snippet} dicts.
    """
    import re
    results = []
    query_lower = query.lower()
    words = query_lower.split()

    for page_num, text in sorted(pages_dict.items()):
        text_lower = text.lower()
        # Find all positions where any query word appears
        for word in words:
            for m in re.finditer(re.escape(word), text_lower):
                start = max(0, m.start() - 60)
                end   = min(len(text), m.end() + 60)
                snippet = text[start:end].replace('\n', ' ').strip()
                # Highlight the match
                snippet = re.sub(
                    f"({re.escape(word)})",
                    r"**\1**",
                    snippet,
                    flags=re.IGNORECASE
                )
                results.append({"page": page_num, "word": word, "snippet": snippet})
                if len(results) >= max_results:
                    return results
    return results
