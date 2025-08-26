import asyncio
import json
import os
import uuid
from typing import List, Optional
from contextlib import AsyncExitStack
import warnings
from datetime import datetime,UTC
from mcp.client.sse import sse_client

from google import genai
from google.genai import types
from mcp import ClientSession
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=ResourceWarning)


def clean_schema(schema):  # Cleans the schema by keeping only allowed keys
    allowed_keys = {"type", "properties", "required", "description", "title", "default", "enum"}
    return {k: v for k, v in schema.items() if k in allowed_keys}


class MCPGeminiAgent:
    def __init__(self, user_id: str):
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.genai_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        self.model = "gemini-2.0-flash"
        self.tools = None
        self.server_params = None
        self.server_name = None
        self.connected = False

        # Conversation tracking
        self.user_id = user_id
        self.session_id = str(uuid.uuid4())
        self.conversation_history = []  # list of dicts {role, text, user_id, session_id, timestamp}

    def log_message(self, role: str, text: str):
        """Record a message in the conversation history."""
        self.conversation_history.append({
            "role": role,
            "text": text,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "timestamp": datetime.now(UTC)
        })

    async def connect_to_server(self) -> bool:
        """Connect to MCP server via SSE."""
        try:
            sse_transport = await self.exit_stack.enter_async_context(sse_client("http://localhost:8000/sse"))
            self.stdio, self.write = sse_transport
            self.session = await self.exit_stack.enter_async_context(ClientSession(*sse_transport))
            await self.session.initialize()
            self.connected = True

            response = await self.session.list_tools()
            tools = response.tools
            print("\nConnected to server with tools:", [tool.name for tool in tools])
            return True
        except Exception as e:
            print(f"Failed to connect to MCP server: {str(e)}")
            self.connected = False
            return False

    async def agent_loop(self, prompt: str):
        """Main conversation loop for processing a user prompt."""
       
        self.log_message("user", prompt)

        # Build contents from conversation history
        contents = [
            types.Content(role=msg["role"], parts=[types.Part(text=msg["text"])])
            for msg in self.conversation_history
        ]

        system_instruction = f"""You are an ai agent used to orangnize orders from users.
Your task is you collect order details from user and successfully save them into sqlite3 db. 
As soon as user asks to order something, follow these steps to complete the task:

1. First get the title of the order by asking, "Please provide a title for this order."
2. Once you have the title, ask for the description of the order by asking, "Please provide a description for this order."
3. Then use the category_finder_tool to categorize the order as generic or bulk.
4. If it is a generic order, collect other information such as brand preference.  
   Use **this session_id: {self.session_id}** and call the generic_order_tool to insert those details into the order table.
5. If it is a bulk order, collect information such as supplier preferences.  
   Use **this session_id: {self.session_id}** and call the bulk_order_tool to insert those details into the order table.
   Remember you already have the session_id, so you don't need to ask for it again.
"""


        mcp_tools = await self.session.list_tools()
        tools = types.Tool(function_declarations=[
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": clean_schema(getattr(tool, "inputSchema", {}))
            }
            for tool in mcp_tools.tools
        ])
        self.tools = tools

        # Initial Gemini request
        response = await self.genai_client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0,
                tools=[tools],
            ),
        )

        # Save assistant's reply
        if response.candidates and response.candidates[0].content.parts:
            assistant_text = response.candidates[0].content.parts[0].text
            self.log_message("assistant", assistant_text)

        turn_count = 0
        max_tool_turns = 10

        # Tool execution loop
        while getattr(response, "function_calls", None) and turn_count < max_tool_turns:
            turn_count += 1
            tool_response_parts: List[types.Part] = []

            for fc_part in response.function_calls:
                tool_name = fc_part.name
                args = fc_part.args or {}
                print(f"Invoking MCP tool '{tool_name}' with arguments: {args}")
                try:
                    tool_result = await self.session.call_tool(tool_name, args)
                    if tool_result.isError:
                        tool_response = {"error": tool_result.content[0].text}
                    else:
                        tool_response = {"result": tool_result.content[0].text}

                except Exception as e:
                    tool_response = {"error": f"Tool execution failed: {type(e).__name__}: {e}"}

                tool_response_parts.append(
                    types.Part.from_function_response(name=tool_name, response=tool_response)
                )

            #contents.append(types.Content(role="assistant", parts=tool_response))
            #contents.append(types.Content(role="assistant", parts=tool_response_parts))
            #contents.append(types.Content(role="assistant", parts=[types.Part(text=tool_response['result'])]))
            
            if "result" in tool_response:
                contents.append(types.Content(role="assistant", parts=[types.Part(text=tool_response['result'])]))
            else:
                contents.append(types.Content(role="assistant", parts=[types.Part(text=tool_response['error'])]))
            print(f"Added {len(tool_response_parts)} tool response(s) to the conversation.")
            print("Requesting updated response from Gemini...")

            response = await self.genai_client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                 system_instruction=system_instruction,
                    temperature=0,
                    tools=[tools],
                ),
            )

            if response.candidates and response.candidates[0].content.parts:
                assistant_text = response.candidates[0].content.parts[0].text
                self.log_message("assistant", assistant_text)

        if turn_count >= max_tool_turns and getattr(response, "function_calls", None):
            print(f"Stopped after {max_tool_turns} tool calls to avoid infinite loops.")

        return response

    async def chat(self):
        """Interactive chat loop."""
        while True:
            try:
                query = input("\nYour query: ").strip()
                if query.lower() == "quit":
                    print("Session ended. Goodbye!")
                    break
                print(f"Processing your request...")
                res = await self.agent_loop(query)
                if res.candidates and res.candidates[0].content.parts:
                    print("\nGemini's answer:")
                    print(res.candidates[0].content.parts[0].text)
            except KeyboardInterrupt:
                print("\nSession interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\nAn error occurred: {str(e)}")

    def save_conversation(self, filepath="conversation_log.json"):
        """Save the conversation history to a file."""
        with open(filepath, "w") as f:
            json.dump(self.conversation_history, f, indent=2)

    async def cleanup(self):
        await self.exit_stack.aclose()


async def main():
    agent = MCPGeminiAgent(user_id="user_123")  # Example user ID
    try:
        await agent.connect_to_server()
        await agent.chat()
    finally:
        agent.save_conversation()
        await agent.cleanup()


if __name__ == "__main__":
    import sys
    import os
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Session interrupted. Goodbye!")
    finally:
        sys.stderr = open(os.devnull, "w")  