from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import streamlit as st
from deep_translator import GoogleTranslator 
from langchain_deepseek import ChatDeepSeek

@st.cache_resource
def load_retriever():
    embeddings=OllamaEmbeddings(model="bge-m3:latest")
    db = Chroma(
        persist_directory="our_database/chroma_storage",
        embedding_function=embeddings
    )
    return db.as_retriever(search_kwargs={"k": 8})

load_dotenv()
# model = ChatDeepSeek(
#     model="deepseek-v4-flash", 
#     temperature=0.1
# )
model=ChatGroq(
    model='openai/gpt-oss-120b',
    temperature=0.1
)

chain = model | StrOutputParser()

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