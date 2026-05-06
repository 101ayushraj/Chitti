from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
model=ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
chain = model | StrOutputParser()
messages=[ SystemMessage(content="You are a helpful assistant that answers questions.")]

def invoke_model(messages):
    return chain.invoke(messages)

while True:
    user_input=input("Enter your question: ")
    messages.append(HumanMessage(content=user_input))
    response = invoke_model(messages)
    print(response)
    messages.append(AIMessage(content=response))
    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the assistant. Goodbye!")
        break