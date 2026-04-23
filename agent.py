# --- LangChain agent ---
from dotenv import load_dotenv
import os
load_dotenv()  # Load environment variables from .env file if it exists

from typing import List
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import START, StateGraph, MessagesState
from langgraph.prebuilt import tools_condition
from langchain_openai import ChatOpenAI
from tools import get_tools

# --- Constants ---
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

with open("system_prompt.txt", "r", encoding="utf-8") as f:
    system_prompt = f.read() 

sys_msg = SystemMessage(content=system_prompt)

chat = ChatOpenAI(
        model="gpt-4",
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.3,
    )

def build_graph():
    # --- Basic Agent Definition ---
    tools = get_tools()
    chat_with_tools = chat.bind_tools(tools)

    def assistant(state: MessagesState):
        return {
            "messages": [chat_with_tools.invoke([sys_msg] + state["messages"])]
        }

    ## Graph
    builder = StateGraph(MessagesState)

    builder.add_node('assistant', assistant)
    builder.add_node('tools', ToolNode(tools))

    builder.add_edge(START, 'assistant')
    builder.add_conditional_edges(
        'assistant',
        tools_condition,
    )
    builder.add_edge('tools', 'assistant')


    return builder.compile()