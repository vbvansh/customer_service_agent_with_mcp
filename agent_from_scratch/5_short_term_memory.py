"""
Short-term memory can be thought of as the working memory of an agent within a single conversation. Typically this just means the conversation history.

## Agent Loops
- This is a simplified example just to show you the mechanics of cycling through a back-and-forth conversation. It's more of a chatbot and it can only respond so it doesn't really have agency yet.
- A complete agent loop will include tool calling: the agent will be able to take actions in its environment, perceive the results, and then decide what to do next. In other words, it will have agency.


"""
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


messages = [
    {
        "role": "system",
        "content": "Your name is Aura. You are a great friend and love banter. Always keep the conversation going and light-hearted.",
    },
]

# We use a while loop to cycle between the user and the agent
while True:
    # We start by accepting user input
    user_input = input("\n\nUser: ")
    if user_input.lower() in ["exit", "quit"]:
        print("\n\nExit command received. Exiting...\n\n")
        break

    # Add the user input to the conversation history
    messages.append({"role": "user", "content": user_input})
    print(f"\n ----- 🥷 Human ----- \n\n{user_input}\n")

    # Invoke the model with the full conversation history
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
    )

    # Add the assistant response to the conversation history and repeat
    assistant_text = response.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": assistant_text})
    print(f"\n ----- 🤖 Assistant ----- \n\n{assistant_text}\n")
