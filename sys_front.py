import streamlit as st
from sys_back import chatbot, DatabaseManager
from langchain_core.messages import BaseMessage, HumanMessage
import sqlite3
import pandas as pd

# Configuration for LangGraph
CONFIG = {'configurable': {'thread_id': 'thread-1'}}

# Initialize database manager for viewing data
if 'db_manager' not in st.session_state:
    st.session_state.db_manager = DatabaseManager()

# Page configuration
st.set_page_config(
    page_title="Multi-Agent Ordering Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Sidebar for additional features
with st.sidebar:
    st.title("🤖 Multi-Agent Chatbot")
    st.markdown("---")
    
    # Session management
    st.subheader("Session Management")
    if st.button("🔄 Reset Conversation"):
        st.session_state['message_history'] = []
        # Reset the chatbot state by creating a new thread
        CONFIG['configurable']['thread_id'] = f'thread-{len(st.session_state.get("message_history", []))}'
        st.rerun()
    
    st.markdown("---")
    
    # View orders
    st.subheader("📦 Recent Orders")
    try:
        conn = sqlite3.connect("chatbot.db")
        orders_df = pd.read_sql_query(
            "SELECT title, product_name, quantity, brand_preference, created_at FROM 'order' ORDER BY created_at DESC LIMIT 5", 
            conn
        )
        conn.close()
        
        if not orders_df.empty:
            st.dataframe(orders_df, use_container_width=True)
        else:
            st.info("No orders yet!")
    except Exception as e:
        st.error(f"Error loading orders: {e}")
    
    st.markdown("---")
    
    # Agent status
    st.subheader("🎯 Current Status")
    if st.session_state.get('message_history'):
        try:
            # Get current state from the graph
            state = chatbot.get_state(CONFIG)
            current_agent = state.values.get('current_agent', 'Orchestrator')
            st.info(f"**Active Agent:** {current_agent}")
            
            # Show order progress
            title = state.values.get('title')
            description = state.values.get('description')
            order_type = state.values.get('order_type')
            
            if title:
                st.success(f"**Title:** {title}")
            if description:
                st.success(f"**Description:** {description[:50]}...")
            if order_type:
                st.success(f"**Order Type:** {order_type.title()}")
                
        except Exception as e:
            st.warning("Status unavailable")
    else:
        st.info("Start a conversation to see status")

# Main chat interface
st.title("🛒 Multi-Agent Ordering System")
st.markdown("**Welcome! I can help you place both individual and bulk orders. Just tell me what you need!**")

# Initialize session state for message history
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

# Display chat history
chat_container = st.container()

with chat_container:
    for message in st.session_state['message_history']:
        with st.chat_message(message['role']):
            st.markdown(message['content'])

# Chat input
user_input = st.chat_input('Type your message here...')

if user_input:
    # Add user message to history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    
    # Display user message
    with st.chat_message('user'):
        st.markdown(user_input)
    
    # Get bot response
    with st.chat_message('assistant'):
        with st.spinner('Processing your request...'):
            try:
                # Create the message stream
                message_stream = chatbot.stream(
                    {'messages': [HumanMessage(content=user_input)]},
                    config=CONFIG,
                    stream_mode='messages'
                )
                
                # Collect the response
                ai_response_content = ""
                response_placeholder = st.empty()
                
                for message_chunk, metadata in message_stream:
                    if hasattr(message_chunk, 'content') and message_chunk.content:
                        ai_response_content += message_chunk.content
                        # Update the placeholder with the current content
                        response_placeholder.markdown(ai_response_content)
                
                # If no streaming content, get the final state
                if not ai_response_content:
                    state = chatbot.get_state(CONFIG)
                    if state.values.get('messages'):
                        last_ai_message = None
                        for msg in reversed(state.values['messages']):
                            if hasattr(msg, 'content') and msg.__class__.__name__ == 'AIMessage':
                                last_ai_message = msg
                                break
                        
                        if last_ai_message:
                            ai_response_content = last_ai_message.content
                            response_placeholder.markdown(ai_response_content)
                
                # Fallback response
                if not ai_response_content:
                    ai_response_content = "I'm ready to help you with your order. What would you like to order?"
                    response_placeholder.markdown(ai_response_content)
                
            except Exception as e:
                ai_response_content = f"Sorry, I encountered an error: {str(e)}. Please try again."
                st.error(ai_response_content)
    
    # Add assistant response to history
    st.session_state['message_history'].append({
        'role': 'assistant', 
        'content': ai_response_content
    })

# Footer with instructions
st.markdown("---")
with st.expander("📋 How to Use This Chatbot"):
    st.markdown("""
    ### 🚀 Getting Started
    1. **Start your order**: Tell me what you want to order (e.g., "I need 10 laptops" or "I want 500 water bottles")
    2. **Provide details**: I'll ask for a title and description
    3. **Specify purpose**: Let me know if it's for personal use or reselling
    4. **Add preferences**: Share any brand or supplier preferences
    5. **Confirm order**: I'll show you a summary and save it to the database
    
    ### 🤖 Agent Types
    - **📋 Orchestrator**: Collects initial information and routes your request
    - **👤 Generic Agent**: Handles individual/small orders (< 50 items)
    - **📦 Bulk Agent**: Handles large orders and wholesale requests (≥ 50 items)
    
    ### ✨ Features
    - **Smart Classification**: Automatically determines if your order is generic or bulk
    - **Agent Handoffs**: Seamlessly transfer between agents if you change your mind
    - **Order History**: View all your orders in the sidebar
    - **Session Management**: Reset conversation anytime using the sidebar button
    
    ### 💡 Example Conversations
    **Generic Order Example:**
    - "I need 5 office chairs"
    - Provide title: "Office Chair Order"
    - Describe: "5 ergonomic chairs for our small office"
    - Purpose: "Personal use"
    - Brand preference: "Herman Miller or similar"
    
    **Bulk Order Example:**
    - "I need 200 t-shirts"
    - Provide title: "T-shirt Bulk Order"  
    - Describe: "200 cotton t-shirts for our company event"
    - Purpose: "Reselling"
    - Supplier preference: "Any eco-friendly supplier"
    """)

# Display current conversation stats
if st.session_state.get('message_history'):
    st.markdown(f"**Conversation Stats:** {len(st.session_state['message_history'])} messages")