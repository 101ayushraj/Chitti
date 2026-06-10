from backend import chain,load_prompt,translate_to_hindi
from langchain_core.messages import HumanMessage, AIMessage
import streamlit as st
import io
from gtts import gTTS
import os
import speech_recognition as sr
 #-----------------utility functions and others functions -----------------#
if 'messages' not in st.session_state:
    st.session_state.messages = [ ]

if 'translated_text' not in st.session_state:
    st.session_state.translated_text = ""

if 'translate_button' not in st.session_state:
    st.session_state.translate_button = False

if 'to_speech_content' not in st.session_state:
    st.session_state.to_speech_content = ""

def load_all_messages():
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content,unsafe_allow_html=True)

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

            role_name = final_state['role']
            message_content = final_state["messages"][-1].content
            ai_response_text = f'<span style="font-size: 22px; font-weight: bold;">{role_name} :</span><br>{message_content}'
            st.session_state.messages.append(AIMessage(content=ai_response_text))
            st.session_state.to_speech_content = ai_response_text
            with st.chat_message("assistant"):
                st.markdown(ai_response_text,unsafe_allow_html=True)



#--------------------audio manager-------------------------------
UNREAL_AUDIO_PATH = r"G:\litho\Saved\UserAudioInput.wav.wav"
PROCESSING_AUDIO_PATH = r"G:\litho\Saved\processing_recording.wav"

def external_unreal_audio_exists():
    return os.path.exists(UNREAL_AUDIO_PATH)

def transcribe_local_wav_file():
    r = sr.Recognizer()
    try:
        with sr.AudioFile(PROCESSING_AUDIO_PATH) as source:
            audio_data = r.record(source)
            transcription = r.recognize_google(audio_data)
            return transcription
    except Exception as e:
        st.error(f"Error reading the audio file {e}")
        return None

def clear_or_delete_processed_wav():
    try:
        if os.path.exists(PROCESSING_AUDIO_PATH):
            os.remove(PROCESSING_AUDIO_PATH) 
    except Exception as e:
        st.error(f"Failed to move/delete the audio file. {e}")

@st.fragment(run_every=2)
def watch_for_unreal_audio():
    if external_unreal_audio_exists():
        st.markdown('***🎙️ Processing Unreal Input...***')
        try:
            if os.path.exists(PROCESSING_AUDIO_PATH):
                os.remove(PROCESSING_AUDIO_PATH)
            os.rename(UNREAL_AUDIO_PATH,PROCESSING_AUDIO_PATH)
        except Exception as e:
            st.write(f"Waiting for file lock to clear... ({e})")
            return

        with st.spinner("Unreal Engine audio detected! Transcribing..."):
            final_prompt = transcribe_local_wav_file()
            # clear_or_delete_processed_wav() 

            if final_prompt: 
                st.session_state.pending_unreal_audio = final_prompt
                st.rerun()

watch_for_unreal_audio()

if "pending_unreal_audio" in st.session_state:
    audio_text = st.session_state.pending_unreal_audio
    del st.session_state.pending_unreal_audio 
    get_response(audio_text)

#---------------------------main ui--------------------=------#

st.sidebar.title("RAG Lithography Assistant")

if button:=st.sidebar.button('clear chat'):
    st.session_state.messages = []
    st.session_state.translated_text = ""
    st.session_state.to_speech_content = ""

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
                    try:
                        final_prompt = r.recognize_google(audio_data)
                    except sr.UnknownValueError:
                            st.error("Could not understand audio.")
                            final_prompt = None
                    except sr.RequestError as e:
                            st.error(f"Google Speech API request failed: {e}")
                            final_prompt = None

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

