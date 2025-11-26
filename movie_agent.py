from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage
import json
import os
from dotenv import load_dotenv

load_dotenv()

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT")

CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "netflix_movies"
WATCHLIST_FILE = "watchlist.json"

# Global conversation memory store
store = {}

""" print("Connecting to movie database...") """

try:
    # Set up Azure OpenAI embeddings
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION
    )
    
    # Load existing vectorstore
    vectorstore = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

except Exception as e:
    print(f"Failed to connect to ChromaDB: {str(e)}")
    exit(1)

""" print(f"Connected! Database contains {len(vectorstore.get()['ids'])} titles\n") """


@tool
def search_movies(query: str) -> str:
    """
    Search for movies or TV shows based on any description, theme, mood, genre, or plot.
    Returns detailed information about matching content.
    
    Args:
        query: What the user is looking for (e.g., "horror movies", "romantic comedy")
    """
    try:
        docs = vectorstore.similarity_search(query, k=3)
        
        if not docs:
            return "No movies found matching that description."
        
        results = []
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata
            content = doc.page_content
            
            # Extract description
            desc_parts = content.split('). ', 1)
            description = desc_parts[1] if len(desc_parts) > 1 else content
            
            result = f"""
{i}. **{meta['title']}** ({meta['release_year']})
   Type: {meta['type']} | Rating: {meta['rating']} | Country: {meta['country']}
   Genres: {meta['listed_in']}
   {description[:180]}{'...' if len(description) > 180 else ''}
"""
            results.append(result)
        
        return "\n".join(results).strip()
        
    except Exception as e:
        return f"Search error: {str(e)}"


@tool
def add_movie_to_watchlist(title: str) -> str:
    """
    Add a movie to the user's watchlist.
    
    Args:
        title: The exact movie title to add
    """
    try:
        title = title.strip()
        
        if not title:
            return "Error: No movie title provided"
        
        # Load watchlist
        watchlist = []
        if os.path.exists(WATCHLIST_FILE):
            with open(WATCHLIST_FILE, 'r') as f:
                watchlist = json.load(f)
        
        # Check duplicates (case-insensitive)
        if any(item.lower() == title.lower() for item in watchlist):
            return f"'{title}' is already in your watchlist."
        
        # Add movie
        watchlist.append(title)
        
        with open(WATCHLIST_FILE, 'w') as f:
            json.dump(watchlist, f, indent=2)
        
        return f"✅ Added '{title}' to your watchlist! ({len(watchlist)} total)"
        
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def view_watchlist() -> str:
    """
    Show all movies in the user's watchlist.
    """
    try:
        if not os.path.exists(WATCHLIST_FILE):
            return "Your watchlist is empty."
        
        with open(WATCHLIST_FILE, 'r') as f:
            watchlist = json.load(f)
        
        if not watchlist:
            return "Your watchlist is empty."
        
        result = f"📋 Your Watchlist ({len(watchlist)} items):\n\n"
        for i, title in enumerate(watchlist, 1):
            result += f"{i}. {title}\n"
        
        return result.strip()
        
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def remove_from_watchlist(title: str) -> str:
    """
    Remove a movie from the watchlist.
    
    Args:
        title: Movie title to remove (supports partial matching)
    """
    try:
        if not os.path.exists(WATCHLIST_FILE):
            return "Watchlist is empty."
        
        with open(WATCHLIST_FILE, 'r') as f:
            watchlist = json.load(f)
        
        if not watchlist:
            return "Watchlist is empty."
        
        title = title.strip().lower()
        
        # Exact match
        for item in watchlist:
            if item.lower() == title:
                watchlist.remove(item)
                with open(WATCHLIST_FILE, 'w') as f:
                    json.dump(watchlist, f, indent=2)
                return f"✅ Removed '{item}' from watchlist. ({len(watchlist)} remaining)"
        
        # Partial match
        matches = [item for item in watchlist if title in item.lower()]
        
        if len(matches) == 1:
            watchlist.remove(matches[0])
            with open(WATCHLIST_FILE, 'w') as f:
                json.dump(watchlist, f, indent=2)
            return f"✅ Removed '{matches[0]}' from watchlist. ({len(watchlist)} remaining)"
        
        elif len(matches) > 1:
            return f"Multiple matches: {', '.join(matches)}. Be more specific."
        
        else:
            return f"'{title}' not found in watchlist."
            
    except Exception as e:
        return f"Error: {str(e)}"
    
llm = AzureChatOpenAI(
    azure_deployment=AZURE_CHAT_DEPLOYMENT,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    temperature=0.3
)

# Tools
tools = [
    search_movies,
    add_movie_to_watchlist,
    view_watchlist,
    remove_from_watchlist
]

# System prompt for the agent
system_prompt = """You are a helpful movie recommendation assistant with a great memory.

IMPORTANT CONTEXT AWARENESS:
- You remember what movies you've just recommended in this conversation
- When the user says "add it" or "add that to my watchlist", you know which movie they mean
- You should intelligently infer from context without asking redundant questions

Your capabilities:
1. Search for movies using the search_movies tool
2. Add movies to watchlist using add_movie_to_watchlist tool
3. View watchlist using view_watchlist tool
4. Remove movies using remove_from_watchlist tool

Guidelines:
- Be conversational and enthusiastic
- When you recommend movies, remember which ones you suggested
- If user says "add it", "save that", "add to my list" - YOU KNOW what "it" refers to from context
- Only ask for clarification if there's genuine ambiguity (multiple movies mentioned)
- Use the exact title from your search results when adding to watchlist

Example flow:
User: "Find me a horror movie"
You: [search and find "The Conjuring"]
User: "Add it to my watchlist"
You: [add "The Conjuring" without asking - you know what "it" is!]

Stay context-aware and minimize unnecessary questions!"""

# Create agent using the modern API
agent_executor = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt
)

def print_welcome():
    print("\n" + "="*70)
    print("AI MOVIE RECOMMENDATION ASSISTANT WITH MEMORY")
    print("="*70)
    print("\nHi! I can help you discover new content to watch and manage your watchlist.")
    print("I remember our conversations, so I can be more helpful and contextual!")
    print("\nType 'exit' to leave\n")

def main():
    print_welcome()
    chat_history = []

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ['exit']:
                print("\nThanks for chatting! Happy watching!\n")
                break
            # Run the agent with memory
            response = agent_executor.invoke({
                "messages": chat_history + [HumanMessage(content=user_input)]
            })

            # Get the last message from the response
            assistant_reply = response['messages'][-1].content
            print(f"\n{assistant_reply}\n")
            
            # Update chat history for context
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=assistant_reply))
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!\n")
            break
        
        except Exception as e:
            print(f"\nError: {str(e)}\n")

if __name__ == "__main__":
    main()