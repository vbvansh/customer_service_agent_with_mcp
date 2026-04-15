# Agent From Scratch

This implementation currently uses the Groq Python SDK for model calls and function/tool calling.

## Getting Started

1. If you haven't already, install dependencies from [../requirements.txt](../requirements.txt).

2. Navigate to the `agents_module/agent_from_scratch` directory and start running the code in any file.
   - Any python file that begins with a number (e.g. 1_file.py) is meant to be run in interactive mode. Highlight the lines of code you want to run and press `shift+enter` to run them. Running the file as a script will produce all of the outputs at once which may not be helpful.

3. Configure environment variables in your `.env` file.
   - `GROQ_API_KEY` (required)
   - `GROQ_MODEL` (optional, defaults to `llama-3.3-70b-versatile`)
   - `TAVILY_API_KEY` (required for web search examples)

4. Make sure dependencies are installed in your environment.
   - At minimum, ensure `groq`, `chromadb`, `langchain-tavily`, `python-dotenv`, and `pydantic` are available.

## Concepts

1. [LLMs](1_llms.py)
   - Make basic API calls to LLM providers.
   - Get structured outputs from LLMs.
   - Stream responses from the LLM.

2. [Tools](2_tool_calling.py)
   - How to use function/tool calling with chat completion models.
   - Notes on portability between provider-specific built-in tools and custom function tools.
   - 5-step process to implement custom tools from scratch with any API.

3. [Retrieval](3_retrieval.py)
   - Implement retrieval on a vector database using ChromaDB.

4. [Long-term Memory](4_long_term_memory.py)
   - Long-term memory enables agents to remember important context across different conversations and sessions.
   - Given an LLM the ability to remember important information about the user.

5. [Short-term Memory](5_short_term_memory.py)
   - Short-term memory can be thought of as the working memory of an agent within a single conversation.

6. [Agent](6_agent.py)
   - Put everything together to build a full customer service agent.
   - The agent can search the web, product and FAQ databases, and manage its own memories to deliver a highly personalized experience to the customer.
   - Understand the agent loop, a core design pattern for agents. It's what gives the agent "agency", or the ability to decide what to do next.

## Resources

- [Groq Docs](https://console.groq.com/docs)
- [Groq Tool Use](https://console.groq.com/docs/tool-use)
- [ChromaDB Docs](https://docs.trychroma.com/docs/overview/getting-started)
- [Tavily Docs](https://docs.tavily.com/sdk/python/quick-start)
- [Anthropic - Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)
