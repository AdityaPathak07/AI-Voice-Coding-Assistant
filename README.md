# Voice-Driven AI Coding Assistant

A voice-driven coding assistant that lets you interact with an LLM hands-free, ask programming questions, and create code files through a tool-enabled LangGraph workflow. The assistant speaks its responses aloud and requests explicit approval before creating or overwriting files.

## Features

- **Voice input:** Captures microphone audio and transcribes speech using Google Speech Recognition.
- **LLM-powered coding help:** Uses Google Gemini through LangChain to answer programming questions.
- **Spoken responses:** Converts assistant replies to speech with OpenAI text-to-speech (`gpt-4o-mini-tts`) and plays audio locally.
- **Streaming responses:** Streams Gemini text into sentence-sized TTS requests while the graph runs; tool-call payloads are not sent to speech.
- **Tool calling:** Exposes a `create_file` tool for writing generated code into the project’s `code_files/` directory.
- **Project understanding:** Lists project files and reads relevant files so the assistant can explain the codebase and how its parts work together.
- **Human-in-the-loop approval:** Uses LangGraph interrupts to ask for confirmation before creating a file or overwriting an existing one.
- **Path validation:** Rejects absolute paths and traversal attempts so generated files remain within `code_files/`.
- **Conversation checkpointing:** Uses LangGraph’s in-memory checkpointer with a thread ID to maintain the session state during execution.
- **Continuous conversation:** Keeps listening until you say `exit` or interrupt the process.

## Workflow

```mermaid
flowchart TD
    A([Start]) --> B[Initialize microphone and LangGraph]
    B --> C[Assistant asks: What can I do for you?]
    C --> D[Listen to microphone]
    D --> E[Speech-to-text with Google Speech Recognition]
    E --> F{Recognized command?}
    F -->|No / timeout| D
    F -->|Yes| G{User said exit?}
    G -->|Yes| H([Stop])
    G -->|No| I[Send user message to LangGraph]
    I --> J[Gemini generates response]
    J --> K{Need file creation?}
    K -->|No| L[Speak response using OpenAI TTS]
    K -->|Yes| M[Call create_file tool]
    M --> N[Validate relative path under code_files/]
    N --> O[LangGraph interrupt requests approval]
    O --> P{User approves?}
    P -->|No| Q[Cancel file operation]
    P -->|Yes| R[Create / overwrite file]
    R --> S[Return file path and result]
    Q --> L
    S --> L
    L --> D
```

## Tech Stack

- Python
- LangGraph (StateGraph, ToolNode, interrupts, in-memory checkpointing)
- LangChain
- Google Gemini (`ChatGoogleGenerativeAI`)
- Google Speech Recognition (`speech_recognition`)
- OpenAI API (text-to-speech and local audio playback)
- `python-dotenv`

## Project Structure

```text
.
├── main.py          # Microphone loop, speech recognition, approval handling
├── graph_file.py    # LangGraph setup, Gemini model, project tools and graph definition
├── code_files/      # Destination for assistant-created files (created as needed)
├── .env             # API keys and optional model configuration (not committed)
└── requirements.txt  # Python dependencies
```

For codebase questions, the assistant uses `all_files` to discover project paths, then `read_project_file` to inspect relevant files before explaining them. Project reads are limited to 20,000 characters per file and the listing is capped at 500 entries. Both tools skip dependency/cache directories and common secret files such as `.env`, credentials JSON files, and private-key files.

## Setup

### 1. Requirements

- Python 3.10+ (use a Python version supported by the packages you install)
- A working microphone
- Audio playback capability
- Google API key for Gemini
- OpenAI API key for speech synthesis

### 2. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 3. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

Create a `requirements.txt` with:

```text
python-dotenv
langchain-core
langchain-google-genai
langgraph
openai
SpeechRecognition
```

Then install:

```bash
pip install -r requirements.txt
```

> Microphone access and audio playback may require platform-specific audio dependencies. Install and configure the appropriate audio backend for your OS if microphone initialization fails.

### 5. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
OPENAI_API_KEY=your_openai_api_key

# Optional: override the default Gemini model
GEMINI_MODEL=gemini-3.1-flash-lite
```

The application also accepts `GEMINI_API_KEY` instead of `GOOGLE_API_KEY`.

**Never commit your `.env` file or API keys.**

## Run

```bash
python main.py
```

Speak naturally when prompted. For example:

- “Explain Python list comprehensions.”
- “Create a Python file that implements binary search.”
- “Write a FastAPI endpoint for a health check.”

When the assistant wants to create or overwrite a file, it displays the target path and asks:

```text
Allow this? Type yes or no:
```

Enter `yes` to approve or `no` to cancel. Files are written under `code_files/`.

Say **“exit”** to stop the assistant.

## Safety Notes

- File writes are restricted to the `code_files/` directory.
- The assistant asks for confirmation before each create/overwrite operation.
- Project-reading tools are restricted to paths inside the project directory and exclude common secret files.
- Review generated code before running it.
- Keep API keys in environment variables and rotate any key that is accidentally exposed.

## Current Limitations

- Speech recognition uses Google’s recognition service and requires network access.
- The assistant’s conversation checkpoint is in-memory; it does not persist across application restarts.
- The interaction is terminal-based; there is no GUI or web interface.
- The voice output uses OpenAI TTS, separate from the Gemini model used for coding responses.

## Future Improvements

- Add streaming speech recognition and lower-latency responses.
- Support configurable output voices and languages.
- Add a desktop or web UI.
- Add tests and structured logging.
- Add persistent checkpoint storage.
- Extend the toolset with safe project-aware code editing and execution controls.

## License

Choose and add a license (for example, MIT) before distributing the project.
