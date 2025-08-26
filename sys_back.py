from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Optional, Dict, Any, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
import sqlite3
import json
import uuid
from datetime import datetime
import re
from enum import Enum

load_dotenv()

# =============================================================================
# DATABASE SETUP
# =============================================================================

class DatabaseManager:
    def __init__(self, db_path: str = "chatbot.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize the database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create conversation table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversation (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                user_input TEXT,
                chatbot_response TEXT,
                agent TEXT NOT NULL
            )
        ''')
        
        # Create order table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS "order" (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                title TEXT,
                description TEXT,
                product_name TEXT,
                quantity INTEGER,
                brand_preference TEXT,
                additional_details TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def log_conversation(self, session_id: str, user_input: str, 
                        chatbot_response: str, agent: str):
        """Log conversation to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO conversation (session_id, user_input, chatbot_response, agent)
            VALUES (?, ?, ?, ?)
        ''', (session_id, user_input, chatbot_response, agent))
        
        conn.commit()
        conn.close()
    
    def save_order(self, session_id: str, order_data: Dict[str, Any]):
        """Save final order to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO "order" (session_id, title, description, product_name, 
                               quantity, brand_preference, additional_details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id,
            order_data.get('title', ''),
            order_data.get('description', ''),
            order_data.get('product_name', ''),
            order_data.get('quantity', 0),
            order_data.get('brand_preference', ''),
            json.dumps(order_data.get('additional_details', {}))
        ))
        
        conn.commit()
        conn.close()

# =============================================================================
# STATE MANAGEMENT
# =============================================================================

class AgentType(str, Enum):
    ORCHESTRATOR = "Orchestrator"
    GENERIC = "Generic"
    BULK = "Bulk"

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    
    # Order-specific state
    current_agent: Optional[str]
    title: Optional[str]
    description: Optional[str]
    product_name: Optional[str]
    quantity: Optional[int]
    brand_preference: Optional[str]
    additional_details: Optional[Dict[str, Any]]
    pending_field: Optional[str]
    order_type: Optional[str]  # "generic" or "bulk"
    session_id: Optional[str]

# =============================================================================
# TOOLS AND UTILITIES
# =============================================================================

def category_finder_tool(description: str = None, type_of_request: str = None) -> str:
    """Classify a request as 'generic' or 'bulk' based on description and type"""
    if not description:
        return "generic"
    
    description_lower = description.lower()
    
    # Extract numbers from description
    numbers = re.findall(r'\d+', description)
    quantities = [int(n) for n in numbers if int(n) > 0]
    
    # Rule-based classification
    bulk_indicators = [
        'bulk', 'wholesale', 'reselling', 'event', 'company', 'employees',
        'mass', 'large quantity', 'corporate', 'business', 'marathon', 
        'onboarding', 'conference', 'office'
    ]
    
    # Check for bulk indicators
    has_bulk_indicator = any(indicator in description_lower for indicator in bulk_indicators)
    
    # Check quantity threshold
    has_large_quantity = any(q >= 50 for q in quantities) if quantities else False
    
    # Check type_of_request
    is_reselling = type_of_request and 'resell' in type_of_request.lower()
    
    if has_bulk_indicator or has_large_quantity or is_reselling:
        return "bulk"
    
    return "generic"

def extract_product_name(description: str) -> str:
    """Extract product name from description"""
    if not description:
        return "Unknown Product"
    
    words = description.lower().split()
    skip_words = {'need', 'want', 'require', 'order', 'buy', 'purchase', 'get', 'bulk', 'i'}
    product_words = [word for word in words if word not in skip_words and not word.isdigit()]
    
    if product_words:
        return ' '.join(product_words[:3]).title()
    
    return "Product from description"

def extract_quantity(description: str) -> int:
    """Extract quantity from description"""
    if not description:
        return 1
    
    numbers = re.findall(r'\d+', description)
    if numbers:
        return int(numbers[0])
    
    return 1

def is_order_change_request(user_input: str) -> bool:
    """Check if user wants to change something about the order"""
    change_indicators = [
        'change', 'modify', 'update', 'actually', 'instead', 'different',
        'wrong', 'mistake', 'correct', 'no wait', 'no actually'
    ]
    return any(indicator in user_input.lower() for indicator in change_indicators)

# =============================================================================
# AGENT NODES
# =============================================================================

def orchestrator_node(state: ChatState) -> Dict[str, Any]:
    """Main orchestrator agent node"""
    
    # Initialize state if needed
    if not state.get('current_agent'):
        state['current_agent'] = AgentType.ORCHESTRATOR
    if not state.get('session_id'):
        state['session_id'] = 'thread-1'  # Use the thread_id from config
    
    last_message = state['messages'][-1].content
    
    # Step 1: Collect title if not present
    if not state.get('title'):
        if not state.get('pending_field'):
            state['pending_field'] = "title"
            response = "Please provide a title for this order."
            db_manager.log_conversation(state['session_id'], last_message, response, "Orchestrator")
            return {
                'messages': [AIMessage(content=response)],
                'pending_field': 'title'
            }
        else:
            state['title'] = last_message.strip()
            state['pending_field'] = "description"
            response = "Great! Now please describe what you want to order."
            db_manager.log_conversation(state['session_id'], last_message, response, "Orchestrator")
            return {
                'messages': [AIMessage(content=response)],
                'title': state['title'],
                'pending_field': 'description'
            }
    
    # Step 2: Collect description if not present
    if not state.get('description'):
        state['description'] = last_message.strip()
        state['pending_field'] = "type_request"
        response = "Is this request for personal use or for reselling?"
        db_manager.log_conversation(state['session_id'], last_message, response, "Orchestrator")
        return {
            'messages': [AIMessage(content=response)],
            'description': state['description'],
            'pending_field': 'type_request'
        }
    
    # Step 3: Collect type of request and classify
    if not state.get('order_type'):
        type_of_request = last_message.strip()
        
        # Use category finder tool to classify
        classification = category_finder_tool(state['description'], type_of_request)
        
        state['order_type'] = classification
        state['pending_field'] = None
        
        # Route to appropriate agent
        if classification == "bulk":
            state['current_agent'] = AgentType.BULK
            response = f"[Handing off to Bulk Order Agent...]\n\nConfirming bulk order: {state['description']}. Any supplier preference or constraints?"
        else:
            state['current_agent'] = AgentType.GENERIC
            response = f"[Handing off to Generic Order Agent...]\n\nConfirming order: {state['description']}. Any brand or vendor preference?"
        
        db_manager.log_conversation(state['session_id'], last_message, response, "Orchestrator")
        
        # Extract product info
        product_name = extract_product_name(state['description'])
        quantity = extract_quantity(state['description'])
        
        return {
            'messages': [AIMessage(content=response)],
            'order_type': classification,
            'current_agent': state['current_agent'],
            'product_name': product_name,
            'quantity': quantity,
            'pending_field': None
        }
    
    # Fallback
    response = "I'm not sure how to help with that. Can you please clarify your request?"
    db_manager.log_conversation(state['session_id'], last_message, response, "Orchestrator")
    return {'messages': [AIMessage(content=response)]}

def generic_agent_node(state: ChatState) -> Dict[str, Any]:
    """Generic order agent node"""
    
    last_message = state['messages'][-1].content
    session_id = state.get('session_id', 'thread-1')
    
    # Handle brand preference or changes
    if not state.get('brand_preference'):
        # Check if user wants to change order
        if is_order_change_request(last_message):
            # Hand off to orchestrator for new order
            response = "[Handing off to Orchestrator Agent...]\n\nI understand you want to change your order. Please provide a title for your new order."
            db_manager.log_conversation(session_id, last_message, response, "Generic")
            return {
                'messages': [AIMessage(content=response)],
                'current_agent': AgentType.ORCHESTRATOR,
                'title': None,
                'description': None,
                'order_type': None,
                'product_name': None,
                'quantity': None,
                'brand_preference': None,
                'pending_field': 'title'
            }
        
        # Set brand preference
        brand_pref = last_message.strip() if last_message.lower() not in ['no', 'none', 'any'] else "No preference"
        
        # Finalize order
        order_summary = {
            "title": state.get('title', 'Generic Order'),
            "description": state.get('description', 'Order description'),
            "product_name": state.get('product_name', 'Unknown Product'),
            "quantity": state.get('quantity', 1),
            "brand_preference": brand_pref
        }
        
        # Save to database
        db_manager.save_order(session_id, order_summary)
        
        response = f"""Here's your order summary:

**Order Title:** {order_summary['title']}
**Product:** {order_summary['product_name']}
**Quantity:** {order_summary['quantity']}
**Brand Preference:** {brand_pref}
**Description:** {order_summary['description']}

Your order has been saved successfully!

**JSON Format:**
```json
{json.dumps(order_summary, indent=2)}
```"""
        
        db_manager.log_conversation(session_id, last_message, response, "Generic")
        
        return {
            'messages': [AIMessage(content=response)],
            'brand_preference': brand_pref
        }
    
    # Handle updates after order completion
    response = "Your order has already been completed. Would you like to start a new order?"
    return {'messages': [AIMessage(content=response)]}

def bulk_agent_node(state: ChatState) -> Dict[str, Any]:
    """Bulk order agent node"""
    
    last_message = state['messages'][-1].content
    session_id = state.get('session_id', 'thread-1')
    
    # Handle supplier preference or changes
    if not state.get('brand_preference'):
        # Check if user wants to change order
        if is_order_change_request(last_message):
            # Hand off to orchestrator for new order
            response = "[Handing off to Orchestrator Agent...]\n\nI understand you want to change your order. Please provide a title for your new order."
            db_manager.log_conversation(session_id, last_message, response, "Bulk")
            return {
                'messages': [AIMessage(content=response)],
                'current_agent': AgentType.ORCHESTRATOR,
                'title': None,
                'description': None,
                'order_type': None,
                'product_name': None,
                'quantity': None,
                'brand_preference': None,
                'pending_field': 'title'
            }
        
        # Set supplier preference
        supplier_pref = last_message.strip() if last_message.lower() not in ['no', 'none', 'any'] else "No preference"
        
        # Finalize bulk order
        order_summary = {
            "title": state.get('title', 'Bulk Order'),
            "description": state.get('description', 'Bulk order description'),
            "product_name": state.get('product_name', 'Unknown Bulk Product'),
            "quantity": state.get('quantity', 100),
            "brand_preference": supplier_pref
        }
        
        # Save to database
        db_manager.save_order(session_id, order_summary)
        
        response = f"""Here's your bulk order summary:

**Order Title:** {order_summary['title']}
**Product:** {order_summary['product_name']}
**Quantity:** {order_summary['quantity']}
**Supplier Preference:** {supplier_pref}
**Description:** {order_summary['description']}

Your bulk order has been saved successfully!

**JSON Format:**
```json
{json.dumps(order_summary, indent=2)}
```"""
        
        db_manager.log_conversation(session_id, last_message, response, "Bulk")
        
        return {
            'messages': [AIMessage(content=response)],
            'brand_preference': supplier_pref
        }
    
    # Handle updates after order completion
    response = "Your bulk order has already been completed. Would you like to start a new order?"
    return {'messages': [AIMessage(content=response)]}

# =============================================================================
# ROUTING LOGIC
# =============================================================================

def route_agent(state: ChatState) -> str:
    """Route to the appropriate agent based on current state"""
    current_agent = state.get('current_agent', AgentType.ORCHESTRATOR)
    
    if current_agent == AgentType.ORCHESTRATOR:
        return "orchestrator"
    elif current_agent == AgentType.GENERIC:
        return "generic_agent"
    elif current_agent == AgentType.BULK:
        return "bulk_agent"
    else:
        return "orchestrator"

# =============================================================================
# GRAPH SETUP
# =============================================================================

# Initialize database manager
db_manager = DatabaseManager()

# Create the state graph
graph = StateGraph(ChatState)

# Add nodes
graph.add_node("orchestrator", orchestrator_node)
graph.add_node("generic_agent", generic_agent_node)
graph.add_node("bulk_agent", bulk_agent_node)

# Add conditional routing from START
graph.add_conditional_edges(
    START,
    route_agent,
    {
        "orchestrator": "orchestrator",
        "generic_agent": "generic_agent",
        "bulk_agent": "bulk_agent"
    }
)

# Add edges back to routing after each node
graph.add_conditional_edges(
    "orchestrator",
    route_agent,
    {
        "orchestrator": "orchestrator",
        "generic_agent": "generic_agent",
        "bulk_agent": "bulk_agent"
    }
)

graph.add_conditional_edges(
    "generic_agent", 
    route_agent,
    {
        "orchestrator": "orchestrator",
        "generic_agent": "generic_agent",
        "bulk_agent": "bulk_agent"
    }
)

graph.add_conditional_edges(
    "bulk_agent",
    route_agent,
    {
        "orchestrator": "orchestrator", 
        "generic_agent": "generic_agent",
        "bulk_agent": "bulk_agent"
    }
)

# Compile the graph
checkpointer = MemorySaver()
chatbot = graph.compile(checkpointer=checkpointer)