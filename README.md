TrustGraph-AI
=============

RAG systems hallucinate. This is my attempt to fix that.

Standard RAG pipelines retrieve documents and immediately feed them to an LLM. The problem? The LLM doesn't know if those documents are actually relevant. It just trusts whatever you give it, which leads to confident-sounding but wrong answers.

Why I Built This
----------------
I got tired of RAG hallucinations. After reading DeepMind's CRAG (Corrective RAG) paper, I decided to implement it myself. The core idea is simple: before generating an answer, force the system to fact-check itself. If the retrieved documents aren't relevant enough, trigger a web search. If they are, use them. The LLM evaluates document relevance at each step, which cuts down on the "making stuff up" problem.

This is my implementation using LangGraph for the state machine and OpenAI's models for the inference.

How It Works
------------
The pipeline is a state graph with five nodes:

1. Query Rewriting: I found that raw user questions often don't match the semantic space of the vectorstore. So I rewrite them first.

2. Vector Retrieval: Standard similarity search from ChromaDB.

3. Relevance Grading: This is the key part - an LLM scores each retrieved document. If nothing scores above 0.7, we bail and hit the web.

4. Web Search Fallback: If retrieval fails, Tavily searches the web. This is optional but recommended.

5. Answer Synthesis: Finally, generate the answer from whatever context we've gathered.

The state flows through these nodes conditionally based on relevance scores. It's basically a decision tree that the LLM controls.

Setup
-----
Clone the repo and install dependencies.

    git clone https://github.com/your-username/TrustGraph-AI
    cd TrustGraph-AI
    
    # Create virtual env
    python3 -m venv venv
    source venv/bin/activate
    
    pip install -r requirements.txt
    cp .env.example .env

Configuration (.env)
--------------------
Open the .env file and add your keys. You need OpenAI for the logic and Tavily for the web search fallback.

    OPENAI_API_KEY=sk-...
    TAVILY_API_KEY=tvly-...

Running the Agent
-----------------
    python main.py

Models Config
-------------
I'm using gpt-4o-mini for grading and rewriting (to save costs), and gpt-4o for the final generation. You can swap models in main.py if you want:

    initialize_llms(
        grader_model="gpt-4o-mini",
        rewriter_model="gpt-4o-mini", 
        generator_model="gpt-4o"
    )

The relevance threshold is set to 0.7 in graph.py. Lower it if you want more lenient filtering, raise it if you're getting too much noise.

Project Structure
-----------------
- graph.py: The state graph and node functions
- main.py: Entry point, LLM initialization, vectorstore setup
- requirements.txt: Dependencies

Dependencies
------------
- langgraph: State machine orchestration
- langchain-openai: OpenAI integration
- chromadb: Vector database
- tavily-python: Web search API

Notes
-----
- Cost: OpenAI API usage incurs costs. Monitor your usage at the OpenAI dashboard.
- Persistence: The vectorstore persists to ./chroma_db/ so you don't have to re-embed your documents every time you run the script.