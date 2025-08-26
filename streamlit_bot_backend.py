from langgraph.graph import StateGraph, START,END
from typing import Literal, TypedDict,Annotated
from langchain_core.messages import BaseMessage,HumanMessage,SystemMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
load_dotenv()
class ChatState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]
    title:str
    description:str 
    product_name:str 
    quantity:str 
    brand_preference:str
    Order_type: str

class Order_type(BaseModel):
     order_type: Literal["generic", "bulk"] = Field(description='type of order')

class desc_title(BaseModel):
    title: str = Field(description='title of the order')
    description: str = Field(description='description of the order')     
    response: str = Field(description='response from the model')
model=ChatGoogleGenerativeAI(model='gemini-2.0-flash')
structured_model_order_type = model.with_structured_output(Order_type)
structured_model_desc_title = model.with_structured_output(desc_title)


def category_finder_tool(state:ChatState):
    description = state['description']
    prompt = f"""
    Classify the following order request as 'generic' or 'bulk'.
    Description: {description}
    Rules:
    - If quantity <= 20 or meant for personal/single use -> generic
    - If quantity > 20 or meant for reselling/mass use -> bulk
    Respond with only one word: generic or bulk.
    """
    Order_type=structured_model_order_type.invoke(prompt).order_type
    return {'order_type': Order_type}



def orchestrator_node(state:ChatState):
    messages = state['messages']
    prompt = f"""
    You are an orchestrator agent that manages the conversation flow and delegates tasks to other agents.
    You have the access to the current of state of conversation.
    """

def description(state:ChatState):
    
  
    messages=[
        SystemMessage(content='You are a multi-agent ordering system. Your goal is to get description and title of the order from user. If user has not provided description and title, ask them to provide it. '),
    ]
    messages.extend(state['messages'])
    result=structured_model_desc_title.invoke(messages)
    description=result.description
    title=result.title
    response=result.response
    state['description'] = description
    state['title'] = title

    return {'messages':response}


def chat_node(state:ChatState):
    
  
    messages=[
        SystemMessage(content='You are a multi-agent ordering system. Your goal is to get description and title of the order from user. If user has not provided description and title, ask them to provide it. '),
    ]
    messages.extend(state['messages'])
    result=structured_model_desc_title.invoke(messages)
    description=result.description
    title=result.title
    response=result.response
    state['description'] = description
    state['title'] = title

    return {'messages':response}

checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)