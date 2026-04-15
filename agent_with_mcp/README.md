# Agent With MCP

This project builds an MCP-powered customer service agent on top of the core patterns from `agent_from_scratch`.

It demonstrates how to:

1. Connect one client to multiple MCP servers.
2. Discover and call MCP tools.
3. Read MCP resources.
4. Execute MCP prompts and feed results back into the agent loop.

The runtime in this folder uses the Groq SDK for model calls.

## Getting Started

1. If you haven't already, install dependencies from [../requirements.txt](../requirements.txt).

2. Navigate to the `agents_module/agent_with_mcp` directory and start running the code in any file.
   - Any python file that begins with a number (e.g. 1_file.py) is meant to be run in interactive mode. Highlight the lines of code you want to run and press `shift+enter` to run them. Running the file as a script will produce all of the outputs at once which may not be helpful.

3. Configure environment variables in your `.env` file.
   - `GROQ_API_KEY` (required)
   - `GROQ_MODEL` (optional, defaults to `llama-3.3-70b-versatile`)
   - `TAVILY_API_KEY` (required for web search tool)

4. Start the retrieval MCP server in one terminal:
   - `uv run python ./tools/retrieval_mcp.py`

5. Run the full agent loop in another terminal:
   - `uv run python ./main.py`

   - The memory MCP server is started automatically from `mcp_config.json` when the client connects.

## Resources

- [Official MCP Docs](https://modelcontextprotocol.io/docs/getting-started/intro)
- [FastMCP Repository](https://github.com/jlowin/fastmcp)
- [Official FastMCP Docs](https://gofastmcp.com/getting-started/welcome)
- [FastMCP Client Setup](https://gofastmcp.com/clients/client)
- [MCP Inspector (requires NodeJS)](https://modelcontextprotocol.io/legacy/tools/inspector#python)
- [Groq Docs](https://console.groq.com/docs)
- [Groq Tool Use](https://console.groq.com/docs/tool-use)
- [ChromaDB Docs](https://docs.trychroma.com/docs/overview/getting-started)
- [Tavily Docs](https://docs.tavily.com/sdk/python/quick-start)
