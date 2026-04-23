# --- tools.py contents ---
import pandas as pd
import tempfile
import os
import PyPDF2
import docx
from typing import List
from langchain_community.tools import TavilySearchResults
from langchain_community.document_loaders import (
    WikipediaLoader,
    ArxivLoader,
)
from langchain_core.tools import Tool, tool
from langchain_community.tools.youtube.search import YouTubeSearchTool
from langchain_experimental.tools import PythonREPLTool
from langchain_core.messages import HumanMessage
from base64 import b64encode
import requests
from agent import chat

import ast
import json
import operator
import re
import subprocess
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from langchain_community.document_loaders import WikipediaLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from helpers import get_prompt, print_debug_trace

@tool
def wiki_search(query: str) -> str:
    """Search Wikipedia for a query and return maximum 2 results.

    Args:
        query: The search query."""
    search_docs = WikipediaLoader(query=query, load_max_docs=2).load()
    formatted_search_docs = "\n\n---\n\n".join(
        [
            f'<Document source="{doc.metadata["source"]}" page="{doc.metadata.get("page", "")}"/>\n{doc.page_content}\n</Document>'
            for doc in search_docs
        ]
    )
    return {"wiki_results": formatted_search_docs}


@tool
def read_document(url: str) -> str:
    """Reads a document from a given URL and returns its content.
    
    Args:
        url: The URL of the document to read."""
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        # Detecta extensión
        ext = url.split('.')[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix='.'+ext) as tmp:
            tmp.write(response.content)
            tmp_path = tmp.name

        if ext == "pdf":
            with open(tmp_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif ext == "docx":
            doc = docx.Document(tmp_path)
            text = "\n".join([p.text for p in doc.paragraphs])
        elif ext in ["csv", "xlsx"]:
            if ext == "csv":
                df = pd.read_csv(tmp_path)
            else:
                df = pd.read_excel(tmp_path)
            text = df.to_string()
        elif ext == "txt":
            with open(tmp_path, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            text = f"Tipo de archivo no soportado: {ext}"

        os.remove(tmp_path)
        return text[:4000]  # Limita la longitud si es necesario
    except Exception as e:
        return f"Error leyendo el documento: {str(e)}"

@tool
def web_search(query: str) -> str:
    """Search Tavily for a query and return maximum 3 results.
    
    Args:
        query: The search query."""
    search_docs = TavilySearchResults(max_results=3).invoke(query=query)
    formatted_search_docs = "\n\n---\n\n".join(
        [
            f'<Document source="{doc.metadata["source"]}" page="{doc.metadata.get("page", "")}"/>\n{doc.page_content}\n</Document>'
            for doc in search_docs
        ])
    return {"web_results": formatted_search_docs}

@tool
def arxiv_search(query: str) -> str:
    """Search Arxiv for a query and return maximum 3 result.

    Args:
        query: The search query."""
    search_docs = ArxivLoader(query=query, load_max_docs=3).load()
    formatted_search_docs = "\n\n---\n\n".join(
        [
            f'<Document source="{doc.metadata["source"]}" page="{doc.metadata.get("page", "")}"/>\n{doc.page_content[:1000]}\n</Document>'
            for doc in search_docs
        ]
    )
    return {"arxiv_results": formatted_search_docs}

# --- CODE INTERPRETER TOOLS ---

@tool
def run_py(code: str) -> str:
    """Execute Python code in a sandboxed subprocess and return last stdout line."""
    try:
        with NamedTemporaryFile(delete=False, suffix=".py", mode="w") as f:
            f.write(code)
            path = f.name
        proc = subprocess.run(
            ["python", path], capture_output=True, text=True, timeout=45
        )
        out = proc.stdout.strip().splitlines()
        return out[-1] if out else ""
    except Exception as exc:
        print(f"[run_py] {exc}")
        return f"py_error:{exc}"

# --- MATHEMATICAL TOOLS ---

# --- DOCUMENT PROCESSING TOOLS ---

# --- IMAGE PROCESSING TOOLS ---

@tool
def vision_task(img_bytes: bytes, question: str) -> str:
    """
    Pass the user's question AND the referenced image to a multimodal LLM and
    return its first line of text as the answer.  No domain assumptions made.
    """
    try:
        b64 = b64encode(img_bytes).decode()
        messages = [
            HumanMessage(
                content=[
                    {"type": "text", "text": question.strip()},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ]
            ),
        ]
        reply = chat.invoke(messages).content.strip()
        return reply
    except Exception as exc:
        print(f"[vision] {exc}")
        return f"img_error:{exc}"


def get_tools() -> List[Tool]:
	return [
		wiki_search,
        web_search,
		arxiv_search,
		PythonREPLTool(),
		YouTubeSearchTool(),
	]