"""
Tools allow agents to take actions on the environment, retrieve additional context, and get feedback from the environment.

## Tool Calling with APIs
https://console.groq.com/docs/tool-use

- Tool calling requires 5 total steps: 
    1. Define the tool as a python function and send the function definition to the LLM model.
    2. The LLM calls the tool by returning a function_call response which includes the name of the tool and the arguments to pass to the tool.
    3. Parse the tool call arguments and execute the function.
    4. Send the tool output back to the LLM.
    5. The LLM returns a final response.
    
    See the guide above for a great illustration of this process.

- Some providers expose built-in tools in their own SDKs, while custom function tools are portable across providers.
"""
from groq import Groq
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
import json
import os

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Understand the tool calling loop
# https://console.groq.com/docs/tool-use

##########################################
# Built-in Tools
##########################################

print(
    "This module focuses on custom function tools for portability. "
    "Provider-specific built-in tools may differ by SDK. "
    "Use custom function tools instead."
)

##########################################
# Function (Custom Tool) Calling
##########################################

# Web search with Tavily
# https://github.com/tavily-ai/langchain-tavily


# 1. Define the tool as a python function
# ----------------------------------------
def search_web(query: str):
    """Search the web and get back a list of search results including the page title, url, and the cleaned content of each webpage.

    Args:
        query: The search query.

    Returns:
        A dictionary of the search results.
    """
    tavily_search = TavilySearch(max_results=3, topic="general")
    response = tavily_search.invoke(input={"query": query})

    return response


# Test the tool and inspect the raw output
search_web("how to make a grilled cheese")


# 2. Define the tool schema
# ----------------------------------------
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web and get back a list of search results including the page title, url, and the cleaned content of each webpage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


# 3. Invoke the model with tools defined
# ----------------------------------------
messages = [
    {
        "role": "system",
        "content": "Your name is Aura. You are a researcher. You have access to a tool called `search_web` that allows you to search the web. Do not rely on your own knowledge, always use the `search_web` tool to answer the user's questions.",
    },
    {"role": "user", "content": "What is the latest news about AI?"},
]

response = client.chat.completions.create(
    model=MODEL,
    tools=tools,
    messages=messages,
    tool_choice="auto",
)

assistant_message = response.choices[0].message
print(assistant_message)

# Add assistant message with tool calls to the conversation
messages.append(
    {
        "role": "assistant",
        "content": assistant_message.content or "",
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in (assistant_message.tool_calls or [])
        ],
    }
)


# 4. Parse the function call arguments and execute the function
# ----------------------------------------
function_call = None
function_call_arguments = None

# iterate to capture parallel function calls
for tool_call in assistant_message.tool_calls or []:
    function_call = tool_call
    function_call_arguments = json.loads(tool_call.function.arguments or "{}")

    result = {"search_results": search_web(**function_call_arguments)}

    # Add the function call output to the conversation
    messages.append(
        {
            "role": "tool",
            "tool_call_id": function_call.id,
            "content": json.dumps(result),
        }
    )

for message in messages:
    print(message)
    print("\n-----\n")


# 5. Invoke the model again with the function call results
# ----------------------------------------

# This step closes the loop with the assistant seeing the function call output and responding with a final answer
response = client.chat.completions.create(
    model=MODEL,
    tools=tools,
    messages=messages,
)

final_text = response.choices[0].message.content
print(final_text)

messages.append({"role": "assistant", "content": final_text})

for message in messages:
    print(message)
    print("\n-----\n")
