
from dotenv import load_dotenv
load_dotenv()

import os
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver


@tool
def google_search(query: str) -> str:
    """Search Google for up-to-date information using a plain-text query."""
    search = GoogleSerperAPIWrapper(
        serper_api_key=os.getenv("SERPER_API_KEY")
    )
    return search.run(query)
    


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY")
)

SYSTEM_PROMPT = """
You are a helpful research assistant with access to Google Search.

You have access to only one tool:
- google_search: Search Google for information.

Always use google_search when current or external information is required.

Never call tools other than google_search.
Never use open_file, browse, or any other unavailable tool.
"""

agent = create_agent(
    model=llm,
    tools=[google_search],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver()
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What is political party of current Prime Minister of Nepal?"}]},
    config={"configurable": {"thread_id": "1"}}
)
print(result["messages"][-1].content)
