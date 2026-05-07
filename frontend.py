from backend import chain
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import streamlit as st

if 'messages' not in st.session_state:
    st.session_state.messages = [ SystemMessage(content="You are a helpful assistant that answers questions.")]

def invoke_model(messages):
    return chain.invoke(messages)

@st.cache_resource
def load_retriver():
    embeddings=OllamaEmbeddings(model="bge-m3:latest")
    db = Chroma(
        persist_directory="our_database/chroma_storage",
        embedding_function=embeddings
    )
    return db.as_retriever(search_kwargs={"k": 8})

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
        retriever = load_retriver()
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
        final_messages = [system_prompt] + st.session_state.messages[-10:]
        with st.spinner("Generating answer -->"):
            full_response = chain.invoke(final_messages)
            st.session_state.messages.append(AIMessage(content=full_response))
            with st.chat_message("assistant"):
                st.markdown(full_response)
    
