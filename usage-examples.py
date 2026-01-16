def example_basic_llm():
    """Example 1: Basic LLM usage"""
    print("\n=== Example 1: Basic LLM ===")
    llm = BasicLLM("microsoft/phi-2")
    response = llm.generate("Write a Python function to calculate factorial:")
    print(response)


def example_simple_rag():
    """Example 2: Simple RAG system"""
    print("\n=== Example 2: Simple RAG ===")
    
    # Create RAG system
    rag = SimpleRAG()
    
    # Add sample documents
    documents = [
        "The Eiffel Tower is located in Paris, France. It was built in 1889.",
        "Python is a high-level programming language created by Guido van Rossum.",
        "Machine learning is a subset of artificial intelligence that focuses on learning from data.",
        "The Amazon rainforest is the world's largest tropical rainforest."
    ]
    rag.add_documents(documents)
    
    # Query
    answer, sources = rag.query("Where is the Eiffel Tower?")
    print(f"Answer: {answer}")
    print(f"\nSources: {sources}")


def example_advanced_rag():
    """Example 3: Advanced RAG with LangChain"""
    print("\n=== Example 3: Advanced RAG ===")
    
    rag = AdvancedRAG("google/flan-t5-base")
    
    # Sample knowledge base
    knowledge = """
    Artificial Intelligence (AI) is transforming healthcare in multiple ways.
    AI algorithms can analyze medical images to detect diseases like cancer.
    Natural Language Processing helps doctors analyze patient records efficiently.
    Machine learning models predict patient outcomes and recommend treatments.
    AI-powered chatbots provide 24/7 patient support and triage.
    """
    
    rag.load_documents(knowledge)
    
    # Query the system
    result = rag.query("How is AI used in healthcare?")
    print(f"Answer: {result['answer']}")
    print(f"\nSources:\n{result['sources']}")


if __name__ == "__main__":
    # Uncomment to run examples
    # example_basic_llm()
    # example_simple_rag()
    # example_advanced_rag()
    
    print("""
    ====================================
    LLM and RAG Setup Complete!
    ====================================
    
    Run the examples above to test different configurations.
    
    Quick Start:
    1. Basic LLM: example_basic_llm()
    2. Simple RAG: example_simple_rag()
    3. Advanced RAG: example_advanced_rag()
    """)