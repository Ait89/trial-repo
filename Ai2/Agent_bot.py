from typing import TypedDict,List,Union
from langchain_core.messages import HumanMessage,AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph,START,END
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    messages:list[Union[HumanMessage,AIMessage]]

llm= ChatOpenAI(model="gpt-4o-mini")

def process(state:AgentState) ->AgentState:
    """this node will do solve the request you input"""
    response=llm.invoke(state["messages"])
    state["messages"].append(AIMessage(content=response.content))
    print(f"\nAI:{response.content}")
    return state