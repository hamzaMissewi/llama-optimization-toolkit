
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

class SimpleRAG:
    """Basic RAG system using ChromaDB and Sentence Transformers"""
    
    def __init__(self, llm_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        # Initialize embedding model
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize vector database
        self.client = chromadb.Client(Settings(anonymized_telemetry=False))
        self.collection = self.client.create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Initialize LLM
        self.llm = BasicLLM(llm_model)
        
    def add_documents(self, documents):
        """Add documents to the vector database"""
        embeddings = self.embedder.encode(documents).tolist()
        ids = [f"doc_{i}" for i in range(len(documents))]
        
        self.collection.add(
            embeddings=embeddings,
            documents=documents,
            ids=ids
        )
        print(f"Added {len(documents)} documents to the database")
        
    def retrieve(self, query, n_results=3):
        """Retrieve relevant documents"""
        query_embedding = self.embedder.encode([query]).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results
        )
        return results['documents'][0]
    
    def query(self, question, max_length=300):
        """RAG query: retrieve context and generate answer"""
        # Retrieve relevant documents
        context_docs = self.retrieve(question)
        context = "\n\n".join(context_docs)
        
        # Create prompt with context
        prompt = f"""Context information:
{context}

Question: {question}

Answer based on the context above:"""
        
        # Generate answer
        answer = self.llm.generate(prompt, max_length=max_length)
        return answer, context_docs
