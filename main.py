import speech_recognition as sr
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from graph_file import create_chat_graph
import asyncio
from openai.helpers import LocalAudioPlayer
from openai import AsyncOpenAI

config = {"configurable": {"thread_id": "voice-session"}}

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

def listen():
    recognizer = sr.Recognizer()
    graph = create_chat_graph()

    try:
        with sr.Microphone() as source:
            asyncio.run(speak("What can i do for you?"))
            print("Calibrating microphone...")
            recognizer.adjust_for_ambient_noise(source, duration=1)

            while True:
                print("Listening... Speak now:")
                try:
                    audio = recognizer.listen(
                        source, timeout=20, phrase_time_limit=20
                    )
                except sr.WaitTimeoutError:
                    continue

                try:
                    text = recognizer.recognize_google(audio)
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

                response = graph.invoke(
                    {"messages": [HumanMessage(content=text)]},
                    config=config,
                )

                while response.get("__interrupt__"):
                    pending = response["__interrupt__"][0]
                    details = pending.value
                    action = "overwrite" if details["overwrites"] else "create"
                    print(f"Assistant wants to {action}: {details['path']}")

                    while True:
                        decision = input("Allow this? Type yes or no: ").strip().lower()
                        if decision in {"yes", "y"}:
                            approved = True
                            break
                        if decision in {"no", "n"}:
                            approved = False
                            break
                        print("Please type yes or no.")

                    response = graph.invoke(
                        Command(resume=approved),
                        config=config,
                    )

                print(response["messages"][-1].text)
    except OSError as error:
        print(f"Could not access the microphone: {error}")
    except KeyboardInterrupt:
        print("\nStopping voice assistant.")


if __name__ == "__main__":
    listen()
