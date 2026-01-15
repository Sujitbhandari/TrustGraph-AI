"""
Main entry point for TrustGraph-AI.

Loading .env at module level so API keys are available everywhere.
This is a bit of a code smell, but it's the simplest way to handle it.
Could refactor to pass keys around, but not worth it for this project.
"""

import os
from typing import List, Optional, Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document
from graph import build_trust_graph, TrustState

# Load environment variables first thing
load_dotenv()


def setup_vectorstore(document_paths: Optional[List[str]] = None, directory_path: Optional[str] = None) -> Chroma:
    """
    Builds the Chroma vectorstore from documents.
    
    I'm using local sentence-transformers embeddings here. They're free, work offline,
    and don't have API rate limits. The persist_directory means we don't have to
    re-embed on every run, which saves time. Chroma handles persistence automatically.
    
    Could switch to OpenAI embeddings for better quality, but local embeddings
    work fine for most use cases and keep costs down.
    
    TODO: Maybe add chunking strategy configuration here?
    """
    loaded_documents: List[Document] = []
    
    if directory_path:
        # Bulk load all .txt files from a directory
        loader = DirectoryLoader(
            directory_path,
            glob="**/*.txt",
            loader_cls=TextLoader,
            show_progress=True
        )
        loaded_documents.extend(loader.load())
    elif document_paths:
        # Load specific files (useful for testing)
        for path in document_paths:
            if os.path.exists(path):
                loader = TextLoader(path)
                loaded_documents.extend(loader.load())
            else:
                print(f"Warning: File not found: {path}")
    else:
        raise ValueError("Either document_paths or directory_path must be provided")
    
    # Using local embeddings - free, works offline, no API limits
    # all-MiniLM-L6-v2 is small, fast, and good enough for most use cases
    print("Loading embedding model (this may take a moment on first run)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    if not loaded_documents:
        print("Warning: No documents loaded. Creating empty vectorstore.")
        return Chroma(embedding_function=embeddings)
    vectorstore = Chroma.from_documents(
        documents=loaded_documents,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    print(f"Loaded {len(loaded_documents)} documents into vectorstore")
    return vectorstore


def initialize_llms(
    grader_model: str = "gpt-4o-mini",
    rewriter_model: str = "gpt-4o-mini",
    generator_model: str = "gpt-4o-mini"
) -> tuple[ChatOpenAI, ChatOpenAI, ChatOpenAI]:
    """
    Sets up three LLM instances for different tasks.
    
    Using the same model for all three, but with different temperatures:
    - Grader: 0.0 (deterministic scoring - want consistency here)
    - Rewriter: 0.3 (slight creativity for query improvement)
    - Generator: 0.7 (natural-sounding answers)
    
    Using gpt-4o-mini - it's cheap and fast. Can switch to gpt-3.5-turbo
    if you want even cheaper, or gpt-4o for better quality.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.strip() == "":
        raise ValueError(
            "OPENAI_API_KEY not found or is empty in environment variables. "
            "Please set it in your .env file. See env.example for reference."
        )
    
    grader_llm = ChatOpenAI(
        model=grader_model,
        temperature=0.0,  # Deterministic for consistent grading
        api_key=api_key
    )
    
    rewriter_llm = ChatOpenAI(
        model=rewriter_model,
        temperature=0.3,  # Slight creativity for query rewriting
        api_key=api_key
    )
    
    generator_llm = ChatOpenAI(
        model=generator_model,
        temperature=0.7,  # Higher temp for natural answers
        api_key=api_key
    )
    
    return grader_llm, rewriter_llm, generator_llm


def initialize_search_tool() -> TavilySearchResults:
    """
    Sets up Tavily for web search fallback.
    
    This is optional - the system works without it, but you lose the fallback
    when vectorstore retrieval fails. Keeping max_results at 3 to keep costs
    down and avoid overwhelming the context window. Could increase if needed.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key or api_key.strip() == "":
        raise ValueError(
            "TAVILY_API_KEY not found or is empty in environment variables. "
            "Please set it in your .env file. See env.example for reference. "
            "Note: TAVILY_API_KEY is optional but required for web search functionality."
        )
    
    return TavilySearchResults(
        tavily_api_key=api_key,
        max_results=3
    )


def run_query(graph: Any, question: str) -> TrustState:
    """
    Executes a single query through the graph.
    
    Initializing the state with empty lists because LangGraph will merge
    the state updates from each node. The initial question gets refined in the
    first node. This pattern took me a bit to get right.
    """
    initial_state: TrustState = {
        "question": question,
        "documents": [],
        "relevant_docs": [],
        "refined_question": question,
        "answer": "",
        "need_web_search": False
    }
    
    final_state = graph.invoke(initial_state)
    return final_state


def main():
    """
    Main entry point. Sets up everything and runs the interactive loop.
    
    Doing all the initialization upfront so errors fail fast. The interactive
    loop is simple - just read input, run the graph, print results. Could
    add a CLI with argparse, but this works fine for now.
    
    TODO: Add proper error logging instead of just printing.
    TODO: Maybe add a batch mode for processing multiple questions?
    """
    print("=" * 60)
    print("TrustGraph-AI: Corrective RAG System")
    print("=" * 60)
    print()
    
    # Fail fast if API key is missing
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key or openai_api_key.strip() == "":
        print("=" * 60)
        print("ERROR: OPENAI_API_KEY not found or is empty")
        print("=" * 60)
        print("Please set OPENAI_API_KEY in your .env file.")
        print("1. Copy env.example to .env: cp env.example .env")
        print("2. Edit .env and add your OpenAI API key")
        print("3. Get your API key from: https://platform.openai.com/api-keys")
        print("=" * 60)
        raise ValueError("OPENAI_API_KEY is required. Please check your .env file.")
    
    print("Initializing components...")
    
    # Setup vectorstore
    knowledge_dir = "./knowledge"
    if os.path.exists(knowledge_dir):
        print(f"Loading documents from {knowledge_dir}...")
        vectorstore = setup_vectorstore(directory_path=knowledge_dir)
    else:
        print(f"Knowledge directory not found: {knowledge_dir}")
        print("Creating empty vectorstore (will rely on web search)...")
        vectorstore = setup_vectorstore(document_paths=[])
    
    # Initialize LLMs
    print("Initializing language models...")
    grader_llm, rewriter_llm, generator_llm = initialize_llms()
    
    # Web search is optional
    search_tool = None
    try:
        search_tool = initialize_search_tool()
        print("Web search tool initialized")
    except ValueError as e:
        print(f"Warning: {e}")
        print("Web search will not be available")
        print("Note: To enable web search, set TAVILY_API_KEY in your .env file")
        search_tool = None
    
    # Build the graph
    print("Building TrustGraph...")
    graph = build_trust_graph(
        vectorstore=vectorstore,
        grader_llm=grader_llm,
        rewriter_llm=rewriter_llm,
        generator_llm=generator_llm,
        search_tool=search_tool
    )
    
    print("TrustGraph ready!")
    print()
    print("=" * 60)
    print("Interactive Query Mode")
    print("Type 'exit' or 'quit' to stop")
    print("=" * 60)
    print()
    
    # Interactive loop
    while True:
        try:
            user_input = input("Ask me anything: ").strip()
            
            if user_input.lower() in ("exit", "quit", "q"):
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            print("\nProcessing query...")
            print("-" * 60)
            
            result = run_query(graph, user_input)
            
            print(f"\nAnswer:\n{result['answer']}")
            print(f"\nRefined Question: {result.get('refined_question', 'N/A')}")
            print(f"Relevant Documents Found: {len(result.get('relevant_docs', []))}")
            print(f"Web Search Used: {result.get('need_web_search', False)}")
            print("-" * 60)
            print()
            
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Goodbye!")
            break
        except Exception as e:
            # TODO: Add proper error logging instead of just printing
            print(f"\nError processing query: {e}")
            print("Please try again.\n")


if __name__ == "__main__":
    main()
