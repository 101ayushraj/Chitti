from backend import chain,load_retriever,load_prompt,translate_to_hindi
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import streamlit as st
import io
from gtts import gTTS
import speech_recognition as sr

 #-------------------------utility functions and others -------------------------#
if 'messages' not in st.session_state:
    st.session_state.messages = [ ]

if 'translated_text' not in st.session_state:
    st.session_state.translated_text = ""

if 'translate_button' not in st.session_state:
    st.session_state.translate_button = False

if 'to_speech_content' not in st.session_state:
    st.session_state.to_speech_content = ""
#---------------------------main ui-------------------------#

st.sidebar.title("RAG Lithography Assistant")
if button:=st.sidebar.button('clear chat'):
    st.session_state.messages = []
    st.session_state.translated_text = ""
    st.session_state.to_speech_content = ""

def load_all_messages():
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)
load_all_messages()

def get_response(user_input: str):
    st.session_state.translated_text = ""
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.write(user_input)
    with st.spinner("searching docs -->"):
        system_prompt = load_prompt(user_input)
        final_messages = [system_prompt] + st.session_state.messages[-10:]
        with st.spinner("Generating answer -->"):
            final_state = chain.invoke({'messages':final_messages})
            ai_response_text=final_state["messages"][-1].content
            st.session_state.messages.append(AIMessage(content=ai_response_text))
            st.session_state.to_speech_content = ai_response_text
            with st.chat_message("assistant"):
                st.markdown(ai_response_text)

if st.session_state.translated_text:
    with st.chat_message("assistant"):
        st.markdown(st.session_state.translated_text)

if user_input := st.chat_input("Enter your question:", accept_audio=True):
    if user_input.audio:
        if user_input.audio:
            with st.spinner("Transcribing audio..."):
                r = sr.Recognizer()
                with sr.AudioFile(user_input.audio) as source:
                    audio_data = r.record(source)
                    final_prompt = r.recognize_google(audio_data)
                    get_response(final_prompt)
    else:
        get_response(user_input.text)



if len(st.session_state.messages) > 0:
    if st.button('Translate to Hindi'):
        with st.spinner("Translating -->"):
            st.session_state.translated_text = translate_to_hindi(st.session_state.messages[-1].content)
            st.session_state.to_speech_content =st.session_state.translated_text
            st.rerun()

    if st.button("Play Audio"):
        with st.spinner("Generating audio -->"):
            sound_file = io.BytesIO()
            is_hindi = any("\u0900" <= char <= "\u097f" for char in st.session_state.to_speech_content)
            lang_code = "hi" if is_hindi else "en"
            tts = gTTS(st.session_state.to_speech_content, lang=lang_code)
            tts.write_to_fp(sound_file)
            sound_file.seek(0)
            st.audio(sound_file,autoplay=False)

        
