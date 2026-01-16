
from pypdf import PdfReader

class PDFRag:
    """RAG system specifically for PDF documents"""
    
    def __init__(self, model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        self.rag = AdvancedRAG(model_name)
        
    def load_pdf(self, pdf_path):
        """Load and process a PDF file"""
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n\n"
        
        self.rag.load_documents(text)
        print(f"Loaded PDF: {pdf_path} ({len(reader.pages)} pages)")
        
    def query(self, question):
        """Query the PDF content"""
        return self.rag.query(question)
