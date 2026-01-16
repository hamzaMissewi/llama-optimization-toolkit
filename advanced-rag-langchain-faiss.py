
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

class AdvancedRAG:
    """Production-ready RAG system with LangChain"""
    
    def __init__(self, model_name="google/flan-t5-base"):
        """
        Good models for RAG:
        - google/flan-t5-base (250M) - Fast, good for Q&A
        - google/flan-t5-large (780M) - Better quality
        - mistralai/Mistral-7B-Instruct-v0.2 (7B) - Best quality
        """
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
        )
        
        # Initialize LLM
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
        
        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=512,
            temperature=0.7
        )
        
        self.llm = HuggingFacePipeline(pipeline=pipe)
        self.vectorstore = None
        
    def load_documents(self, documents, chunk_size=500, chunk_overlap=50):
        """Load and process documents"""
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len
        )
        
        if isinstance(documents, str):
            documents = [documents]
            
        chunks = text_splitter.create_documents(documents)
        
        # Create vector store
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        print(f"Loaded {len(chunks)} chunks into vector store")
        
    def setup_qa_chain(self):
        """Setup the question-answering chain"""
        template = """Use the following context to answer the question.
If you don't know the answer, say so - don't make up information.

Context: {context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
        
    def query(self, question):
        """Query the RAG system"""
        if self.vectorstore is None:
            raise ValueError("No documents loaded. Call load_documents() first.")
        
        if not hasattr(self, 'qa_chain'):
            self.setup_qa_chain()
            
        result = self.qa_chain({"query": question})
        return {
            "answer": result["result"],
            "sources": [doc.page_content for doc in result["source_documents"]]
        }
