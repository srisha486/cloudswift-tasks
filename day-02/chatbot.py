from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()

config = types.GenerateContentConfig(
    system_instruction="You are a concise, helpful CloudSwift assistant.",
    thinking_config=types.ThinkingConfig(thinking_level="low"),
)

chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=config,
)

print("Chat starts here... type 'exit' or 'quit' to close")

while True:
    user_input = input("User: ").strip()
    if user_input.lower() in ("exit", "quit"):
        print("Goodbye!")
        break
    if not user_input:
        continue

    response = chat.send_message(user_input)
    print("Bot:", response.text)