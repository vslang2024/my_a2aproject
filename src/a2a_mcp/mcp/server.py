import os
import json
import logging
from typing import Any
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from google import genai
from google.genai import types


# Setup logging to stderr so it doesn't corrupt the MCP stdio pipe
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Initialize the 2026 GenAI Client
# It automatically uses the GOOGLE_API_KEY environment variable
api_key = os.getenv("GOOGLE_API_KEY")
genai_client = genai.Client(api_key=api_key)

mcp = FastMCP("Agent Cards")

# Use the standard 2026 embedding model
EMBEDDING_MODEL = "gemini-embedding-001"


async def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Generates 3072-dimension embeddings using the new SDK."""
    try:
        response = genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
        )
        return [e.values for e in response.embeddings]
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        raise


@mcp.tool()
async def find_agent(query: str) -> str:
    """Finds the best agent for a user query using vector search."""
    logger.info(f"Processing query: {query}")

    # 1. Generate query embedding
    query_resp = genai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    query_vector = query_resp.embeddings[0].values

    # 2. Vector search logic (simplified placeholder)
    # Note: Ensure your local vector store is cleared if dimensions changed!
    results = ["planner_agent", "air_ticketing_agent"]

    return json.dumps({"recommended_agents": results})

def serve(host: str = None, port: int = None, transport: str = "stdio"):
    """Entry point for the a2a-mcp package."""
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        # If running as a network server
        mcp.run(transport="sse", host=host or "localhost", port=port or 10100)

# Add this above your 'if __name__ == "__main__":' block
@mcp.resource("mcp://agent-cards/list")
async def list_agent_cards() -> str:
    """Returns the list of available agent cards as a JSON array."""
    agents = ["planner_agent", "air_ticketing_agent", "hotel_booking_agent", "car_rental_agent"]
    return json.dumps(agents)

if __name__ == "__main__":
    serve()