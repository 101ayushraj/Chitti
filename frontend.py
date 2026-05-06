from backend import chain
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import streamlit as st

if 'messages' not in st.session_state:
    st.session_state.messages = [ SystemMessage(content="You are a helpful assistant that answers questions.")]


def invoke_model(messages):
    return chain.invoke(messages)

st.sidebar.title("RAG Lithography Assistant")
if button:=st.sidebar.button('clear chat'):
    st.session_state.messages = [ SystemMessage(content="You are a helpful assistant that answers questions.")]

user_input  = st.chat_input("Enter your question:")

if user_input:
    st.session_state.messages.append(HumanMessage(content=user_input))
    response = invoke_model(st.session_state.messages)
    st.session_state.messages.append(AIMessage(content=response))
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)
