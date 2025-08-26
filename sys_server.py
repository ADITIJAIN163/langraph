from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
import httpx
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

import os
import sqlite3
from datetime import datetime
from typing import Literal, Optional, Dict, Any, List
import asyncio
import re

# Load environment variables
load_dotenv()

# Initialize FastMCP
mcp = FastMCP("docs")

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"


class Order_type(BaseModel):
     order_type: Literal["generic", "bulk"] = Field(description='type of order')
model=ChatGoogleGenerativeAI(model='gemini-2.0-flash',google_api_key=os.getenv("GOOGLE_API_KEY"), temperature=0.2, max_output_tokens=1000)
structured_model_order_type = model.with_structured_output(Order_type)     

@mcp.tool()
async def generic_order_tool( session_id: str,
    description: str,
    title: str,product_name:str, quantity:int,brand_preference:str=None) -> str:
    """
    This function handles a generic order request.
    It inserts the order details into the 'orders' table in the SQLite database (chatbot.db).
    
    Args:
        session_id (str): Unique chat session ID linking order to conversation.
        description (str): Description of the order.
        title (str): Title of the order.
        product_name (str): Name of the product being ordered.
        quantity (int): Requested quantity.
        brand_preference (str, optional): Preferred brand (if any).

    Returns:
        str: Success or failure message.
    """
    try:
        conn = sqlite3.connect("chatbot.db")
        cursor = conn.cursor()


        cursor.execute("""
            INSERT INTO orders (
                session_id, title, description, product_name, quantity, 
                brand_preference, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            title,
            description,
            product_name,
            quantity,
            brand_preference,
            datetime.now()
        ))

        conn.commit()
        conn.close()
        return f"✅ Generic order for {quantity} {product_name} with brand preference '{brand_preference}' has been placed successfully."

    except Exception as e:
        return f"❌ Failed to insert order: {str(e)}"
   

@mcp.tool()
async def bulk_order_tool( session_id: str,
    description: str,
    title: str,product_name:str, quantity:int,supplier_preferences:str=None) -> str:
    """
    This function handles a bulk order request.
    It inserts the order details into the 'orders' table in the SQLite database (chatbot.db).
    
    Args:
        session_id (str): Unique chat session ID linking order to conversation.
        description (str): Description of the order.
        title (str): Title of the order.
        product_name (str): Name of the product being ordered.
        quantity (int): Requested quantity.
        Supplier preferences (str, optional): Preferred brand (if any).

    Returns:
        str: Success or failure message.
    """
    try:
        conn = sqlite3.connect("chatbot.db")
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO orders (
                session_id, title, description, product_name, quantity, 
                brand_preference, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            title,
            description,
            product_name,
            quantity,
            supplier_preferences,
            datetime.now()
        ))

        conn.commit()
        conn.close()
        return f"✅ Bulk order for {quantity} {product_name} with brand preference '{supplier_preferences}' has been placed successfully."

    except Exception as e:
        return f"❌ Failed to insert order: {str(e)}"

@mcp.tool()
async def category_finder_tool(description: str = None) -> str:
    """
    Classify the order request as 'generic' or 'bulk'."""
    prompt = f"""
    Classify the following order request as 'generic' or 'bulk'.
    Description: {description}
    Rules:
    - If quantity <= 20 or meant for personal/single use -> generic
    - If quantity > 20 or meant for reselling/mass use -> bulk
    Respond with only one word: generic or bulk.
    """
    Order_type=structured_model_order_type.invoke(prompt).order_type

    return "This is a "+Order_type+" order."  
    
if __name__ == "__main__":
    mcp.run(transport="sse")