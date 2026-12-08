import asyncio
import re
import speech_recognition as sr
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.types import Command
from graph_file import create_chat_graph
from openai.helpers import LocalAudioPlayer
from openai import AsyncOpenAI

config = {"configurable": {"thread_id": "voice-session"}}
MAX_TTS_CHUNK_CHARACTERS = 180


async def speak(openai: AsyncOpenAI, text: str):
    async with openai.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice="cedar",
        input=text,
        instructions="Speak in a cheerful and positive tone.",
        response_format="pcm",
    ) as response:
        await LocalAudioPlayer().play(response)


def _text_from_chunk(chunk: AIMessageChunk) -> str:
    content = chunk.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block
            if isinstance(block, str)
            else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or (
                isinstance(block, dict)
                and isinstance(block.get("text"), str)
            )
        )
    return ""


def _take_speech_chunks(buffer: str, force: bool = False) -> tuple[list[str], str]:
    chunks = []
    while buffer:
        sentence_end = re.search(r"[.!?](?:\s+|$)", buffer)
        if sentence_end:
            end = sentence_end.end()
        elif len(buffer) >= MAX_TTS_CHUNK_CHARACTERS:
            end = buffer.rfind(" ", 0, MAX_TTS_CHUNK_CHARACTERS)
            if end <= 0:
                end = MAX_TTS_CHUNK_CHARACTERS
        elif force:
            end = len(buffer)
        else:
            break

        text = buffer[:end].strip()
        if text:
            chunks.append(text)
        buffer = buffer[end:].lstrip()
    return chunks, buffer


async def _speak_queued_chunks(
    queue: asyncio.Queue[str | None], openai: AsyncOpenAI
):
    while True:
        text = await queue.get()
        if text is None:
            return
        await speak(openai, text)


async def _invoke_graph_and_speak(graph, graph_input, openai: AsyncOpenAI):
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    speaker_task = asyncio.create_task(_speak_queued_chunks(queue, openai))
    response_state = None
    interrupts = ()
    text_buffer = ""
    streamed_speech = False
    stream_completed = False

    try:
        async for event in graph.astream(
            graph_input,
            config=config,
            stream_mode=["messages", "values"],
            version="v2",
        ):
            if event["type"] == "values":
                response_state = event["data"]
                interrupts = event["interrupts"]
                continue

            if event["type"] != "messages":
                continue

            chunk, metadata = event["data"]
            if (
                metadata.get("langgraph_node") != "chatbot"
                or not isinstance(chunk, AIMessageChunk)
                or chunk.tool_call_chunks
            ):
                continue

            text = _text_from_chunk(chunk)
            if not text.strip():
                continue

            streamed_speech = True
            text_buffer += text
            speech_chunks, text_buffer = _take_speech_chunks(text_buffer)
            for speech_chunk in speech_chunks:
                await queue.put(speech_chunk)

        stream_completed = True
    finally:
        if stream_completed:
            speech_chunks, text_buffer = _take_speech_chunks(
                text_buffer, force=True
            )
            for speech_chunk in speech_chunks:
                await queue.put(speech_chunk)
        await queue.put(None)
        await speaker_task

    if response_state is None:
        raise RuntimeError("The graph stream ended without a state snapshot.")

    response = dict(response_state)
    if interrupts:
        response["__interrupt__"] = interrupts
    return response, streamed_speech

async def listen():
    recognizer = sr.Recognizer()
    graph = create_chat_graph()

    try:
        async with AsyncOpenAI() as openai:
            with sr.Microphone() as source:
                await speak(openai, "What can I do for you?")
                print("Calibrating microphone...")
                await asyncio.to_thread(
                    recognizer.adjust_for_ambient_noise, source, duration=1
                )

                while True:
                    print("Listening... Speak now:")
                    try:
                        audio = await asyncio.to_thread(
                            recognizer.listen,
                            source,
                            timeout=20,
                            phrase_time_limit=20,
                        )
                    except sr.WaitTimeoutError:
                        continue

                    try:
                        text = await asyncio.to_thread(
                            recognizer.recognize_google, audio
                        )
                    except sr.UnknownValueError:
                        print("Could not understand the audio. Please try again.")
                        continue
                    except sr.RequestError as error:
                        print(f"Speech recognition request failed: {error}")
                        continue

                    print(f"You said: {text}")
                    if text.strip().lower().rstrip(" .!?") == "exit":
                        print("Stopping voice assistant.")
                        break

                    response, streamed_speech = await _invoke_graph_and_speak(
                        graph,
                        {"messages": [HumanMessage(content=text)]},
                        openai,
                    )

                    while response.get("__interrupt__"):
                        pending = response["__interrupt__"][0]
                        details = pending.value
                        action = "overwrite" if details["overwrites"] else "create"
                        print(f"Assistant wants to {action}: {details['path']}")

                        while True:
                            decision = (
                                await asyncio.to_thread(
                                    input, "Allow this? Type yes or no: "
                                )
                            ).strip().lower()
                            if decision in {"yes", "y"}:
                                approved = True
                                break
                            if decision in {"no", "n"}:
                                approved = False
                                break
                            print("Please type yes or no.")

                        response, streamed_speech = await _invoke_graph_and_speak(
                            graph, Command(resume=approved), openai
                        )

                    final_message = response["messages"][-1]
                    assistant_text = final_message.text
                    print(assistant_text)
                    if not streamed_speech and assistant_text.strip():
                        await speak(openai, assistant_text)

    except OSError as error:
        print(f"Could not access the microphone: {error}")
    except KeyboardInterrupt:
        print("\nStopping voice assistant.")


if __name__ == "__main__":
    asyncio.run(listen())
