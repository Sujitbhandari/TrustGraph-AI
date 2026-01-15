"""
CRAG implementation using LangGraph.

Using TypedDict for state because LangGraph expects it. Gives us type safety
without the overhead of a full class. Could use a dataclass, but this works.
"""

from typing import List, Dict, Any, TypedDict, Annotated, Optional
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import operator


class TrustState(TypedDict):
    """
    State that flows through the graph. Using Annotated[List, operator.add] 
    so LangGraph knows how to merge state when nodes return partial updates.
    Took me a while to figure this out - the operator.add is the key.
    """
    question: str
    documents: Annotated[List[Document], operator.add]
    relevant_docs: List[Document]
    refined_question: str
    answer: str
    need_web_search: bool


def optimize_search_query(state: TrustState, rewriter_llm: ChatOpenAI) -> Dict[str, Any]:
    """
    Rewrites the user's question to improve retrieval quality.
    
    Found that raw questions often don't match the embedding space well.
    This step bridges that gap. Using temp 0.3 to keep it creative but
    not too wild. Could go lower, but then rewrites get too literal.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a query optimization expert. Rewrite user questions to be more precise and effective for information retrieval."),
        ("human", "Rewrite this question to improve search results:\n\n{question}\n\nReturn only the rewritten question, nothing else.")
    ])
    
    chain = prompt | rewriter_llm
    response = chain.invoke({"question": state["question"]})
    
    refined = response.content.strip()
    
    # Fallback to original if LLM returns empty (shouldn't happen, but defensive)
    # TODO: Maybe add retry logic here if the response is garbage
    return {
        "refined_question": refined if refined else state["question"]
    }


def fetch_context_vectors(state: TrustState, vectorstore: Chroma, top_k: int = 5) -> Dict[str, Any]:
    """
    Retrieves documents from vectorstore using the refined query.
    
    Using top_k=5 as default. Experimented with 3-10 and 5 seems like
    a good balance between coverage and noise. 
    
    TODO: Make this configurable per-query based on question complexity.
    TODO: Could add reranking here, but that's probably overkill for now.
    """
    query = state.get("refined_question", state["question"])
    retrieved_chunks = vectorstore.similarity_search(query, k=top_k)
    
    return {
        "documents": retrieved_chunks
    }


def evaluate_relevance(state: TrustState, grader_llm: ChatOpenAI, threshold: float = 0.7) -> Dict[str, Any]:
    """
    The core of CRAG: grade each document's relevance.
    
    Using a separate LLM call per document because I want independent
    scores. Could batch this, but quality drops. The threshold of 0.7 is
    pretty strict - I'd rather trigger web search than use bad context.
    
    This is the expensive part. Each doc gets its own API call. Could optimize
    by using a smaller model or batching, but haven't needed to yet.
    
    TODO: Add caching for repeated document evaluations.
    TODO: Consider using a smaller/faster model for grading to save costs.
    FIXME: Should probably chunk long documents instead of truncating.
    """
    question = state["question"]
    retrieved_docs = state.get("documents", [])
    
    if not retrieved_docs:
        # No docs = definitely need web search
        return {
            "relevant_docs": [],
            "need_web_search": True
        }
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a document relevance evaluator. Rate how relevant each document is to the question on a scale of 0.0 to 1.0."),
        ("human", "Question: {question}\n\nDocument:\n{doc_content}\n\nRespond with JSON: {{\"score\": <float between 0.0 and 1.0>, \"reasoning\": \"<brief explanation>\"}}")
    ])
    
    parser = JsonOutputParser()
    chain = prompt | grader_llm | parser
    
    verified_docs: List[Document] = []
    
    for doc in retrieved_docs:
        try:
            # Truncating to 1000 chars to avoid token limits and keep costs down
            # This is a hack - should chunk properly, but works for now
            result = chain.invoke({
                "question": question,
                "doc_content": doc.page_content[:1000]
            })
            verification_score = float(result.get("score", 0.0))
            
            if verification_score >= threshold:
                verified_docs.append(doc)
        except Exception as e:
            # If grading fails, skip the doc rather than crashing
            # In production, I'd log this properly with context
            print(f"Error evaluating document: {e}")
            continue
    
    # If nothing passed the threshold, we need web search
    need_web_search = len(verified_docs) == 0
    
    return {
        "relevant_docs": verified_docs,
        "need_web_search": need_web_search
    }


def web_search_documents(state: TrustState, search_tool: Optional[TavilySearchResults], max_results: int = 3) -> Dict[str, Any]:
    """
    Fallback to web search when vectorstore retrieval fails.
    
    Treating web search results as automatically relevant since we only
    hit this path when local retrieval failed. Could add another relevance
    check here, but that seems like overkill. Web results are usually decent.
    
    TODO: Maybe add a quick relevance check even for web results?
    """
    if search_tool is None:
        print("Warning: Web search requested but TAVILY_API_KEY is not configured.")
        print("Please set TAVILY_API_KEY in your .env file to enable web search.")
        return {
            "documents": [],
            "relevant_docs": []
        }
    
    query = state.get("refined_question", state["question"])
    
    try:
        search_results = search_tool.invoke({"query": query, "max_results": max_results})
        
        # Convert Tavily results to Document format for consistency
        # Tavily's API is a bit inconsistent, so handling both dict and string results
        web_docs = []
        for result in search_results:
            if isinstance(result, dict):
                content = result.get("content", result.get("snippet", ""))
                metadata = {
                    "source": result.get("url", "web"),
                    "title": result.get("title", "")
                }
                web_docs.append(Document(page_content=content, metadata=metadata))
            else:
                # Handle edge case where Tavily returns strings (shouldn't happen, but does)
                web_docs.append(Document(page_content=str(result), metadata={"source": "web"}))
        
        return {
            "documents": web_docs,
            "relevant_docs": web_docs  # Web results are trusted since we only use them when local fails
        }
    except Exception as e:
        # If web search fails, return empty rather than crashing
        # TODO: Add retry logic here if the API flakes out
        print(f"Error in web search: {e}")
        return {
            "documents": [],
            "relevant_docs": []
        }


def synthesize_answer(state: TrustState, generator_llm: ChatOpenAI) -> Dict[str, Any]:
    """
    Final step: generate answer from verified context.
    
    Using temp 0.7 here to keep answers natural. Context is already verified,
    so we can be more creative. Separating contexts with "---" to help the
    LLM distinguish between sources. Tried other separators, this works best.
    """
    question = state["question"]
    verified_docs = state.get("relevant_docs", [])
    
    if verified_docs:
        context_chunks = [doc.page_content for doc in verified_docs]
        context_text = "\n\n---\n\n".join(context_chunks)
    else:
        # This shouldn't happen if the graph is working correctly, but defensive
        # programming and all that
        context_text = "No relevant documents found."

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant. Answer questions based on the provided context. If the context doesn't contain enough information, say so."),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nProvide a comprehensive answer:")
    ])
    
    chain = prompt | generator_llm
    response = chain.invoke({
        "context": context_text,
        "question": question
    })
    
    answer = response.content.strip()
    
    return {
        "answer": answer
    }


def should_web_search(state: TrustState) -> str:
    """
    Routing function for the conditional edge.
    
    LangGraph needs a function that returns the next node name. Simple
    boolean check here. Could make this more sophisticated, but this works.
    """
    if state.get("need_web_search", False):
        return "web_search"
    return "synthesize"


def build_trust_graph(
    vectorstore: Chroma,
    grader_llm: ChatOpenAI,
    rewriter_llm: ChatOpenAI,
    generator_llm: ChatOpenAI,
    search_tool: Optional[TavilySearchResults]
) -> StateGraph:
    """
    Assembles the state graph.
    
    Flow: rewrite -> retrieve -> grade -> (web_search OR synthesize) -> end
    
    Using lambdas to curry the LLM instances into the node functions.
    LangGraph expects nodes to take state and return state updates, so this
    is the cleanest way to pass dependencies. Tried other approaches, this
    is the least messy.
    
    TODO: Could extract the node registration into a helper, but YAGNI for now.
    """
    workflow = StateGraph(TrustState)
    
    # Register all nodes
    workflow.add_node("optimize_search_query", lambda state: optimize_search_query(state, rewriter_llm))
    workflow.add_node("fetch_context_vectors", lambda state: fetch_context_vectors(state, vectorstore))
    workflow.add_node("evaluate_relevance", lambda state: evaluate_relevance(state, grader_llm))
    workflow.add_node("web_search_documents", lambda state: web_search_documents(state, search_tool))
    workflow.add_node("synthesize_answer", lambda state: synthesize_answer(state, generator_llm))
    
    workflow.set_entry_point("optimize_search_query")
    
    # Linear flow until the decision point
    workflow.add_edge("optimize_search_query", "fetch_context_vectors")
    workflow.add_edge("fetch_context_vectors", "evaluate_relevance")
    
    # Conditional routing based on relevance scores
    workflow.add_conditional_edges(
        "evaluate_relevance",
        should_web_search,
        {
            "web_search": "web_search_documents",
            "synthesize": "synthesize_answer"
        }
    )
    
    # Web search always leads to synthesis
    workflow.add_edge("web_search_documents", "synthesize_answer")
    
    # Synthesis is terminal
    workflow.add_edge("synthesize_answer", END)
    
    return workflow.compile()
