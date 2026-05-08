from backend import chain,load_retriever,load_prompt
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import streamlit as st

 #-------------------------utility functions and others -------------------------#
if 'messages' not in st.session_state:
    st.session_state.messages = [ ]

# def invoke_model(messages):
#     return chain.invoke(messages)



#---------------------------main ui-------------------------#

st.sidebar.title("RAG Lithography Assistant")
if button:=st.sidebar.button('clear chat'):
    st.session_state.messages = [ SystemMessage(content="You are a helpful assistant that answers questions.")]

user_input  = st.chat_input("Enter your question:")

if user_input:
    st.session_state.messages.append(HumanMessage(content=user_input))
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)

    with st.spinner("searching docs -->"):
        system_prompt = load_prompt(user_input)
        final_messages = [system_prompt] + st.session_state.messages[-10:]
        with st.spinner("Generating answer -->"):
            full_response = chain.invoke(final_messages)
            st.session_state.messages.append(AIMessage(content=full_response))
            with st.chat_message("assistant"):
                st.markdown(full_response)
    
