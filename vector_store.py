from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

class VectorStore:
    def __init__(self, embedding_model="sentence-transformers/all-MiniLM-L6-v2"):
        self.embedder = HuggingFaceEmbeddings(model_name=embedding_model)
        self.index = None
        self.texts = None

    def build(self, chunks):
        print("🔹 Generating embeddings locally...")
        texts = chunks  # chunks are plain strings
        embeddings = self.embedder.embed_documents(texts)

        # Combine text and embeddings
        text_embeddings = list(zip(texts, embeddings))

        # Build FAISS index
        self.index = FAISS.from_embeddings(text_embeddings, embedding=self.embedder)
        self.texts = texts
        print(f"✅ Built FAISS index with {len(texts)} text chunks.")

    def save(self, path="vector_store"):
        if self.index is None:
            raise ValueError("Vector store not built yet.")
        self.index.save_local(path)
        print(f"✅ Vector store saved to '{path}'")

    def load(self, path="vector_store"):
        # allow loading your own pickle safely
        self.index = FAISS.load_local(
            path, 
            self.embedder, 
            allow_dangerous_deserialization=True
        )
        print(f"✅ Vector store loaded from '{path}'")

    def similarity_search(self, query, k=5):
        if self.index is None:
            raise ValueError("Vector store not built yet.")
        return self.index.similarity_search(query, k=k)
