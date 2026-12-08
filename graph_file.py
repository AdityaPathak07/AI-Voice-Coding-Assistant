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

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "code_files"
IGNORED_DIRECTORIES = {".git", "venv", ".venv", "__pycache__", "node_modules"}
SENSITIVE_FILE_NAMES = {"credentials.json", "secrets.json", "service-account.json"}
SENSITIVE_FILE_SUFFIXES = {".key", ".pem", ".p12", ".pfx"}
MAX_PROJECT_FILES = 500
MAX_FILE_CHARACTERS = 20_000
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError(
        "Set GOOGLE_API_KEY (or GEMINI_API_KEY) in your environment or .env file."
    )

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    api_key=GOOGLE_API_KEY,
    streaming=True,
)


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

def _resolve_project_path(relative_path: str) -> Path:
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Use a relative path inside the project directory.")

    resolved_path = (PROJECT_ROOT / path).resolve()
    if resolved_path != PROJECT_ROOT and PROJECT_ROOT not in resolved_path.parents:
        raise ValueError("The path must be inside the project directory.")
    return resolved_path


def _is_ignored_project_path(path: Path) -> bool:
    for part in path.parts:
        name = part.lower()
        if (
            name in IGNORED_DIRECTORIES
            or name == ".env"
            or name.startswith(".env.")
            or name in SENSITIVE_FILE_NAMES
            or Path(name).suffix in SENSITIVE_FILE_SUFFIXES
        ):
            return True
    return False


def _raise_walk_error(error: OSError) -> None:
    raise error


@tool
def all_files(root_path: str = ".") -> str:
    """List project files under a relative directory; skips dependencies, caches, and secrets."""
    directory = _resolve_project_path(root_path)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a project directory: {root_path}")

    entries: list[Path] = []
    truncated = False

    for current_directory, directory_names, file_names in os.walk(
        directory, topdown=True, onerror=_raise_walk_error
    ):
        current_path = Path(current_directory)
        directory_names[:] = sorted(
            name
            for name in directory_names
            if not (current_path / name).is_symlink()
            and not _is_ignored_project_path(current_path / name)
        )

        for name in directory_names:
            entry = current_path / name
            if len(entries) >= MAX_PROJECT_FILES:
                truncated = True
                break
            entries.append(entry)
        if truncated:
            break

        for name in sorted(file_names):
            entry = current_path / name
            if (
                entry.is_symlink()
                or _is_ignored_project_path(entry)
                or PROJECT_ROOT not in entry.resolve().parents
            ):
                continue
            if len(entries) >= MAX_PROJECT_FILES:
                truncated = True
                break
            entries.append(entry)
        if truncated:
            break

    project_relative_root = directory.relative_to(PROJECT_ROOT)
    root_label = str(project_relative_root) if project_relative_root.parts else "."
    lines = [f"Project files under {root_label}:"]
    for entry in sorted(entries, key=lambda item: str(item.relative_to(directory)).lower()):
        relative_path = entry.relative_to(directory)
        indent = "  " * (len(relative_path.parts) - 1)
        suffix = "/" if entry.is_dir() else ""
        lines.append(f"{indent}{relative_path.name}{suffix}")
    if truncated:
        lines.append(f"... listing stopped at {MAX_PROJECT_FILES} entries.")
    if not entries:
        lines.append("(No project files found.)")
    return "\n".join(lines)


@tool
def read_project_file(relative_path: str) -> str:
    """Read a UTF-8 project file by relative path, excluding secrets and limiting output size."""
    file_path = _resolve_project_path(relative_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Project file not found: {relative_path}")
    if _is_ignored_project_path(file_path):
        raise ValueError("This project file is excluded from assistant access.")

    try:
        with file_path.open("r", encoding="utf-8") as project_file:
            content = project_file.read(MAX_FILE_CHARACTERS + 1)
    except UnicodeDecodeError:
        return f"Cannot read {relative_path}: the file is not UTF-8 text."

    if len(content) > MAX_FILE_CHARACTERS:
        content = content[:MAX_FILE_CHARACTERS]
        content += f"\n\n[Truncated after {MAX_FILE_CHARACTERS} characters.]"
    return f"Contents of {file_path.relative_to(PROJECT_ROOT)}:\n{content}"


tools = [create_file, all_files, read_project_file]
llm_with_tools = llm.bind_tools(tools)


async def chatbot(state: MessagesState):
    system_prompt = SystemMessage(
        content=(
            "You are a voice-driven coding assistant that can explain this project's structure and code. "
            "Help solve programming problems clearly. For questions about the project, first use all_files "
            "to discover relevant paths, then use read_project_file to inspect relevant source files before "
            "answering. Do not claim to have inspected files you have not read, and mention the relevant "
            "project-relative paths in your explanation. When the user asks you to create or save code to "
            "a file, use the create_file tool and keep files in code_files/. "
            "After creating a file, tell the user its path. When calling a tool, emit only the tool call "
            "and no user-facing narration in that same assistant message."
        )
    )
    result = await llm_with_tools.ainvoke([system_prompt, *state["messages"]])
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
