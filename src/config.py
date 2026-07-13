import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.observability import configure_langsmith_env

load_dotenv()
configure_langsmith_env()

llm_main = ChatOpenAI(
    model=os.environ.get("OPENAI_GPT4o_MODEL", "gpt-4o"),
    api_key=os.environ["OPENAI_API_KEY"],
    temperature=0,
    streaming=True,
)

llm_mini = ChatOpenAI(
    model=os.environ.get("OPENAI_GPT4o_mini_MODEL", "gpt-4o-mini"),
    api_key=os.environ["OPENAI_API_KEY"],
    temperature=0,
    streaming=True,
)

embeddings = OpenAIEmbeddings(
    model=os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    api_key=os.environ["OPENAI_API_KEY"],
)
