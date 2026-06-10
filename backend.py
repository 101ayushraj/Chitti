from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, SystemMessage
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import streamlit as st
from deep_translator import GoogleTranslator 
from langgraph.graph import StateGraph,START
from typing import TypedDict,Annotated,Literal
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_core.tools import tool
import json
import os
import time


@st.cache_resource
def load_retriever():
    embeddings=OllamaEmbeddings(model="bge-m3:latest")
    db = Chroma(
        persist_directory="our_database/chroma_storage",
        embedding_function=embeddings
    )
    return db.as_retriever(search_kwargs={"k": 8})

load_dotenv()

model=ChatGroq(
    model='openai/gpt-oss-120b',
    temperature=0.1
)
model_for_role=ChatGroq(
    model='llama-3.3-70b-versatile',
    temperature=0.1
)

def load_prompt(user_input):
    retriever = load_retriever()
    retrieved_docs = retriever.invoke(user_input)
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    prompt_instructions = f"""You are an expert, highly accurate AI assistant for NIT Rourkela. Obey the following rules with absolute precision:

        ### KNOWLEDGE & CONTEXT RULES:
        1. Use ONLY the following retrieved documents to answer the user's question accurately.
        2. If the answer is not contained within the provided context, you must explicitly say that you do not know based on official files. Do not guess or hallucinate information.

        ### LANGUAGE & FORMATTING RULES:
        3. Respond strictly in the exact same language the user used for their input.
        4. DO NOT announce or state the name of the language you detected. Start your answer immediately.
        5. If the input is in Hindi, your entire response MUST be in pure Hindi using the Devanagari script (e.g., नमस्ते). 
        6. When speaking Hindi, translate everything EXCEPT for universally recognized technical terms, mathematical formulas, and programming concepts, which must remain in English.
        7. If the input is in English, respond exclusively in English.
        8. Never mix languages for general conversation. No 'Hinglish'.
        9. Keep your answer strictly under 300 words strictly.

        CONTEXT FROM COLLEGE DOCUMENTS:
        {context_text}
        """
    system_prompt = SystemMessage(content=prompt_instructions)
    return system_prompt

def translate_to_hindi(text):
    return GoogleTranslator(source='auto', target='hi').translate(text)


#------------------ Lang graph integration --------------
@tool
def spawn_geometry(commands: list[dict]):
    """
    Trigger this tool strictly when the user explicitly commands the system to draw, create, or spawn a geometric shape in the viewport.
    
    Rules:
    - NEVER guess or hallucinate dimensions if they are not provided.
    - Map user synonyms to the exact allowed shape strings below.
    - All angles are ABSOLUTE with respect to the x-axis (0.0 = Right/Horizontal, 90.0 = Up/Vertical, 180.0 = Left, 270.0 = Down).

    Args:
        commands (list[dict]): A chronological list of drawing steps to execute. Each dictionary in the list MUST contain:
            - 'shape' (str): Exactly "line", "polygon", or "circle". Do not capitalize. (Map "square", "rectangle", "triangle" to "polygon" or break them into a series of "line" commands).
            - 'size' (float): The numerical length or radius. MUST be a positive float. Default to 100.0 if unspecified.
            - 'angle' (float): The angle of the shape with respect to the x-axis in an anticlockwise direction. Extract directly from the user's prompt. If the user does not specify an angle, you MUST default to 0.0. Use standard notation like if prompt says vertical then it will be 90.0 if said horizontal then it will be 0.0 
            
    Examples:
        User: "Draw a square of size 200"
        commands = [
            {"shape": "line", "size": 200.0, "angle": 0.0},
            {"shape": "line", "size": 200.0, "angle": 90.0},
            {"shape": "line", "size": 200.0, "angle": 180.0},
            {"shape": "line", "size": 200.0, "angle": 270.0}
        ]
        
        User: "Draw a spiral starting from 500, reducing by 50 each time until it reaches 50."
        commands = [
            {"shape": "line", "size": 500.0, "angle": 0.0},
            {"shape": "line", "size": 450.0, "angle": 90.0},
            {"shape": "line", "size": 400.0, "angle": 180.0},
            {"shape": "line", "size": 350.0, "angle": 270.0},
            {"shape": "line", "size": 300.0, "angle": 0.0},
            {"shape": "line", "size": 250.0, "angle": 90.0},
            {"shape": "line", "size": 200.0, "angle": 180.0},
            {"shape": "line", "size": 150.0, "angle": 270.0},
            {"shape": "line", "size": 100.0, "angle": 0.0},
            {"shape": "line", "size": 50.0, "angle": 90.0}
        ]
    """


    
    mailbox_dir = r"G:/litho/Content"
    mailbox_path = os.path.join(mailbox_dir, "unreal_mailbox.json")

    if not os.path.exists(mailbox_dir):
        os.makedirs(mailbox_dir)
        
    command_packet = {
        "commands": commands,
        "command_id": str(time.time())
    }

    with open(mailbox_path, "w") as json_file:
        json.dump(command_packet, json_file, indent=4)
        
    log_message = f"Successfully dispatched a sequence of {len(commands)} drawing commands to Unreal Engine to draw your dezired shape."
    return log_message

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages] 
    role: str

class RoleMaker(BaseModel):
    """The LLM reads this schema and its descriptions to choose the next route."""
    role: Literal["Safety Agent", "Maintainance Agent", "Draw Agent", "Chatbot"] = Field(
        description="""Choose the best agent based on these strict guidelines:
        - 'Safety Agent': Select if the question is related to hazards, emergency stops, operating thresholds, or safety compliance.
        - 'Maintainance Agent': Select if the question is about hardware wear and tear, servicing, calibration, or maintenance schedules.
        - 'Draw Agent': Select if the user commands the system to draw, make, generate, or display something on the Unreal Engine interface (e.g., 'make a rectangle').
        - 'Chatbot': Select for greetings, casual conversation, or anything that doesn't fit the technical categories above.
        """
    )



tools=[spawn_geometry]
llm_with_tools=model.bind_tools(tools)

def chat_node(state:ChatState):
    """
    LLM can answer or request tool call in available tools
    """
    messages=state['messages']
    response=llm_with_tools.invoke(messages)
    return {'messages':[response]}

def role_decide(state:ChatState):
    """
    LLLM will use this to decide which role is current llm is doing 
    """
    llm_role=model_for_role.with_structured_output(RoleMaker)
    user_input=state['messages'][-1].content
    decision=llm_role.invoke(user_input)
    return{'role':decision.role}

tool_node=ToolNode(tools)
#-------------here is the main graph----------
graph=StateGraph(ChatState)

graph.add_node('chat_node',chat_node)
graph.add_node('tools',tool_node)
graph.add_node('role_decide',role_decide)

graph.add_edge(START,'chat_node')
graph.add_edge(START,'role_decide')
graph.add_conditional_edges('chat_node',tools_condition)
graph.add_edge('tools','chat_node')

chain=graph.compile()

