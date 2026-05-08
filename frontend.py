from backend import chain,load_retriever,load_prompt,translate_to_hindi
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import streamlit as st
# from deep_translator import GoogleTranslator
from deep_translator import GoogleTranslator 
 #-------------------------utility functions and others -------------------------#
if 'messages' not in st.session_state:
    st.session_state.messages = [ ]

if 'translated_text' not in st.session_state:
    st.session_state.translated_text = ""

if 'translate_button' not in st.session_state:
    st.session_state.translate_button = False

#---------------------------main ui-------------------------#

def load_all_messages():
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)

st.sidebar.title("RAG Lithography Assistant")
if button:=st.sidebar.button('clear chat'):
    st.session_state.messages = []
    st.session_state.translate_button = False

user_input  = st.chat_input("Enter your question:")
if user_input:
    st.session_state.messages.append(HumanMessage(content=user_input))
    load_all_messages()

    with st.spinner("searching docs -->"):
        system_prompt = load_prompt(user_input)
        final_messages = [system_prompt] + st.session_state.messages[-10:]
        with st.spinner("Generating answer -->"):
            full_response = chain.invoke(final_messages)
            st.session_state.messages.append(AIMessage(content=full_response))
            with st.chat_message("assistant"):
                st.markdown(full_response)

if len(st.session_state.messages) > 0:
    if translate_button := st.button("Translate to Hindi"):
        st.session_state.translate_button = True
    

if st.session_state.translate_button:
    st.session_state.translate_button = False
    load_all_messages()
    with st.spinner("Translating -->"):
        st.session_state.translated_text = translate_to_hindi(st.session_state.messages[-1].content)
        with st.chat_message("assistant"):
            st.markdown(st.session_state.translated_text)
        
            

    
    
