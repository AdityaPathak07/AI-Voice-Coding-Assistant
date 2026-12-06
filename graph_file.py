import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt
import asyncio
from openai.helpers import LocalAudioPlayer
from openai import AsyncOpenAI

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "code_files"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError(
        "Set GOOGLE_API_KEY (or GEMINI_API_KEY) in your environment or .env file."
    )

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
    api_key=GOOGLE_API_KEY,
)

async def speak(text: str):
    async with AsyncOpenAI() as openai:
        async with openai.audio.speech.with_streaming_response.create(
            model="gpt-4o-mini-tts",
            voice="cedar",
            input=text,
            instructions="Speak in a cheerful and positive tone.",
            response_format="pcm",
        ) as response:
            await LocalAudioPlayer().play(response)

@tool
def create_file(relative_path: str, content: str) -> str:
    """Create or replace a file inside code_files/; relative_path starts there, e.g. sum.py."""
    relative_file = Path(relative_path)
    if relative_file.is_absolute() or ".." in relative_file.parts:
        raise ValueError("Use a relative file path inside code_files/.")

    target = (OUTPUT_DIR / relative_file).resolve()
    if target == OUTPUT_DIR.resolve() or OUTPUT_DIR.resolve() not in target.parents:
        raise ValueError("The file must be inside code_files/.")

    approved = interrupt(
        {
            "path": str(target.relative_to(PROJECT_ROOT)),
            "overwrites": target.exists(),
        }
    )
    if approved is not True:
        return f"Cancelled writing {target.relative_to(PROJECT_ROOT)}."

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Created {target.relative_to(PROJECT_ROOT)}"


tools = [create_file]
llm_with_tools = llm.bind_tools(tools)


def chatbot(state: MessagesState):
    system_prompt = SystemMessage(
        content=(
            "You are a voice-driven coding assistant. Help solve programming "
            "problems clearly. When the user asks you to create or save code to "
            "a file, use the create_file tool and keep files in code_files/. "
            "After creating a file, tell the user its path."
        )
    )
    result = llm_with_tools.invoke([system_prompt, *state["messages"]])
    if result.text:
     asyncio.run(speak(result.text))
    return {"messages": [result]}


def route_after_tools(state: MessagesState):
    last_message = state["messages"][-1]
    if (
        isinstance(last_message, ToolMessage)
        and isinstance(last_message.content, str)
        and last_message.content.startswith("Cancelled writing ")
    ):
        return END
    return "chatbot"


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_conditional_edges("tools", route_after_tools)

def create_chat_graph():
    return graph_builder.compile(checkpointer=InMemorySaver())
