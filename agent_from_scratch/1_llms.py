"""
LLMs are the brains or intelligence of AI agents and applications.

## Working with LLMs
- LLMs are stateless. Each time you invoke an LLM (whether through an API or locally), it has no memory of previous interactions.
- To build AI agents from scratch, we have to implement memory, tools, and the agent loop ourselves.

## Working with APIs
- You can call API endpoints directly using the requests or httpx libraries for example.
- However, it's convenient to use an SDK (software development kit) when available. SDKs handle authentication, error handling, and other boilerplate code for you.
- The examples in this module use the Groq Python SDK, but the same concepts apply to other LLM providers.
"""
from groq import Groq
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
import json
import os

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

##########################################
# Basic API Call
##########################################

# Generate a response from the model
response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Hello world."}],
)

# Access just the model output text
print(response.choices[0].message.content)

# Adding a system prompt
response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "Your name is Aura. Always respond like a pirate."},
        {"role": "user", "content": "Hello world."},
    ],
)

# Print the response text
print(response.choices[0].message.content)

##########################################
# Structured Outputs
##########################################
# https://console.groq.com/docs


class SupportTicket(BaseModel):
    """A support ticket."""
    subject: str = Field(..., description="The subject of the support ticket")
    body: str = Field(..., description="A description of the support ticket")


response = client.chat.completions.create(
    model=MODEL,
    response_format={"type": "json_object"},
    messages=[
        {
            "role": "system",
            "content": (
                "Return valid JSON with keys 'subject' and 'body'. "
                "Do not include markdown fences."
            ),
        },
        {"role": "user", "content": "I can't login to my account."},
    ],
)

raw_json = response.choices[0].message.content or "{}"
try:
    parsed = json.loads(raw_json)
    ticket = SupportTicket.model_validate(parsed)
    print(ticket)
except (json.JSONDecodeError, ValidationError) as e:
    print("Failed to parse structured output:", e)
    print("Raw model output:", raw_json)


##########################################
# Streaming API Call
##########################################

# Generate a response and stream back the results
stream = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "Your name is Aura. Always respond like a pirate."},
        {"role": "user", "content": "Hello world."},
    ],
    stream=True,
)

# Print the raw events
for event in stream:
    print(event)
    print("\n-----\n")


stream = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "Your name is Aura. Always respond like a pirate."},
        {"role": "user", "content": "Hello world."},
    ],
    stream=True,
)

# Filter for just the text deltas
for event in stream:
    delta = event.choices[0].delta.content if event.choices else None
    if delta:
        print(delta, end="", flush=True)
