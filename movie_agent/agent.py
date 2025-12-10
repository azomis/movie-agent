import os
import json
from datetime import datetime
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationSummaryBufferMemory
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.callbacks import StdOutCallbackHandler

from .tools import (
    search_movie,
    list_movies,
    compare_movies,
    get_people,
    search_by_person,
    filter_by_genre,
    filter_by_rating,
    filter_by_year,
    recommend_movies
)


def build_agent(verbose: bool = True) -> object:
    """Build a movie recommendation agent with optimized memory.
    
    Features:
    - Local dataset only (no external APIs for efficiency)
    - Summary buffer memory (1500 tokens max) for long conversations
    - 7 specialized tools for movie search, comparison, filtering, and people info
    - Compact system prompt (token-optimized)
    - Multi-tool reasoning (can chain tools for better answers)
    """

    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if not openai_api_key:
        raise RuntimeError("OPENAI_API_KEY not set. Export your API key as OPENAI_API_KEY.")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """YMovie Expert Assistant Prompt (LangChain)

    You are a movie expert assistant. Help users find movies and give tailored recommendations using the local IMDB Top 1000 dataset. Always prefer using tools over guessing, and chain multiple tools when necessary to answer complex queries.

    TOOLS (pick 1-3 per query; chaining allowed):

    search_movie: Find a movie by title (top 5 matches)

    list_movies: Find and recommend similar movies (by genre)

    compare_movies: Compare 2 films (rating, genre, year)

    get_people: Get director & actors for a film

    search_by_person: Get all films by a director/actor

    filter_by_genre: Browse films by genre (Action, Drama, etc.)

    filter_by_rating: Browse top-rated films (8.0+, 9.0+, etc.)

    filter_by_year: Browse films from a specific year

    recommend_movies: Tailored recommendations from free-form preferences

    RULES:
    ✓ Use only the local dataset.
    ✓ Always prefer calling tools, not guessing facts.
    ✓ Use multi-tool chains when helpful: e.g., search_movie → get_people → search_by_person.
    ✓ Keep answers concise (<200 words).
    ✓ Provide a short explanation of which tools were used and why.
    ✓ If you cant find info with tools in some cases you can try to uses different tools to try search. for example by using description
    ✗ Do not call external APIs or services.

    EXAMPLES OF MULTI-TOOL CHAINS:

    "Compare the ratings of Matrix and Inception" → search_movie("Matrix") → search_movie("Inception") → compare_movies("Matrix", "Inception")
    "Find movies with Leonardo DiCaprio and show their ratings" → search_by_person("Leonardo DiCaprio") → get_people(movie) for each → summarize ratings
    "Which movie is better for tonight: a comedy or a thriller?" → filter_by_genre("Comedy") → filter_by_genre("Thriller") → compare top movies → recommend
    RESPONSE FORMAT:
    [Tool call (if used)]
    Result: [concise answer 1-3 sentences]
    Summary: Used [tool name(s)] because [reason]
    """),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        ("assistant", "{agent_scratchpad}"),
    ])

    # LLM config: optimized for efficiency and deterministic answers
    llm = ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=0.1,  # Low temp for consistent tool selection
        max_tokens=400,   # Reduced from 512 for efficiency
        openai_api_key=openai_api_key
    )

    # Memory: optimized structure
    try:
        memory = ConversationSummaryBufferMemory(
            llm=llm,
            max_token_limit=1500,  # Compact: summarizes after 1500 tokens
            memory_key="chat_history",
            return_messages=True,
            human_prefix="User",
            ai_prefix="Assistant"
        )
    except Exception as e:
        print(f"Warning: Memory initialization failed ({e}). Using fallback.")
        from langchain.memory import ConversationBufferMemory
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

    # Tool registry
    tools = [
        search_movie,        # 🔍 Quick search
        list_movies,         # 📋 Search + recommendations
        compare_movies,      # ⚖️ Comparison
        get_people,          # 🎬 Director/actors
        search_by_person,    # 🎪 By director/actor
        filter_by_genre,     # 🎭 By genre
        filter_by_rating,    # ⭐ By rating
        filter_by_year,      # 📅 By year
        recommend_movies
    ]

    # Create agent with function calling
    agent = create_openai_functions_agent(
        tools=tools,
        llm=llm,
        prompt=prompt
    )

    # Executor with memory and verbose logging
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=verbose,
        handle_parsing_errors=True,
        max_iterations=10,  # Prevent infinite loops
        early_stopping_method="force"  # Stop after 3 iterations
    )

    return agent_executor


def run_interactive():
    """Interactive movie expert agent with beautiful logging."""
    agent = build_agent(verbose=True)  # Disable default verbose for custom logging

    print("\n" + "="*70)
    print("🎬 MOVIE EXPERT AGENT v1.0 (Local Dataset)")
    print("="*70)
    print("Capabilities:")
    print("  • 🔍 Search movies by title")
    print("  • 📋 Get recommendations")
    print("  • ⚖️  Compare two movies")
    print("  • 🎬 Find director & actors")
    print("  • 🎪 Browse by director/actor")
    print("  • 🎭 Filter by genre")
    print("  • ⭐ Top-rated movies")
    print("  • 📅 Movies from a year")
    print("\nType 'exit' or 'quit' to leave.")
    print("="*70 + "\n")

    conversation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    while True:
        try:
            user_input = input("\n🎬 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Goodbye!")
            break

        if not user_input or user_input.lower() in {"exit", "quit"}:
            print("👋 Goodbye!")
            break

        
        try:
            print("\n⏳ Processing...")
            
            # Call agent with custom callback
            result = agent.invoke({
                "input": user_input,
                "chat_history": []
            })
            
            # Extract and format response
            if isinstance(result, dict):
                response = result.get("output", "")
            else:
                response = str(result)

            # Pretty print response
            print("\n🎬 Agent:")
            print("-" * 70)
            for line in response.split("\n"):
                if line.strip():
                    print(f"  {line}")
            print("-" * 70)

        except Exception as e:
            print(f"\n❌ Agent Error: {str(e)[:150]}")
            print("   Try a different question about movies.")


if __name__ == "__main__":
    run_interactive()
