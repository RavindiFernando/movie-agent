# Movie Agent 🎬

An intelligent movie recommendation agent powered by Azure OpenAI and ChromaDB that helps you discover Netflix content based on your preferences.

## Features

- 🎯 **Smart Recommendations**: Get personalized movie and TV show suggestions
- 💾 **Persistent Memory**: The agent remembers your conversation history and preferences
- 📝 **Watchlist Management**: Add and manage your personal watchlist
- 🔍 **Rich Search**: Search through Netflix catalog with natural language queries
- 🤖 **Conversational AI**: Chat naturally about movies and get intelligent responses

## Setup

### Prerequisites

- Python 3.8+
- Azure OpenAI account with API access

### Installation

1. Clone this repository:
```bash
git clone <your-repo-url>
cd movie_agent
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Configure your environment:
   - Copy `.env.example` to `.env`
   - Fill in your Azure OpenAI credentials:
```env
AZURE_OPENAI_API_KEY=your_api_key_here
AZURE_OPENAI_ENDPOINT=your_endpoint_here
AZURE_OPENAI_API_VERSION=2023-05-15
AZURE_EMBEDDING_DEPLOYMENT=your_embedding_deployment_name
AZURE_CHAT_DEPLOYMENT=your_chat_deployment_name
```

4. Build the knowledge base (first time only):
```bash
python knowledge_builder.py
```

5. Run the movie agent:
```bash
python movie_agent.py
```

## Usage

Once the agent is running, you can:

- Ask for movie recommendations: *"I want a romantic comedy from the 2000s"*
- Get specific information: *"Tell me about Stranger Things"*
- Manage your watchlist: *"Add The Crown to my watchlist"*
- Have natural conversations about movies and shows

## Project Structure

```
movie_agent/
├── movie_agent.py          # Main agent application
├── knowledge_builder.py    # Script to build the movie knowledge base
├── requirements.txt        # Python dependencies
├── .env                   # Environment variables (not in repo)
├── .env.example           # Example environment configuration
├── .gitignore            # Git ignore rules
├── watchlist.json        # Your personal watchlist (auto-generated)
├── conversation_memory.json # Conversation history (auto-generated)
└── chroma_db/            # Vector database (auto-generated)
```

## How It Works

1. **Knowledge Base**: Uses the Netflix dataset from Hugging Face to create embeddings
2. **Vector Search**: ChromaDB stores and searches movie embeddings for relevant content
3. **AI Agent**: Azure OpenAI powers the conversational interface and recommendations
4. **Memory**: Maintains conversation context and user preferences

## Contributing

Feel free to submit issues and enhancement requests!

