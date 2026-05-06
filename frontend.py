from backend import chain
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from streamlit import st

messages=[ SystemMessage(content="You are a helpful assistant that answers questions.")]

def invoke_model(messages):
    return chain.invoke(messages)

if __name__ == "__main__":
    while True:
        user_input = input("Enter your question: ")
        if user_input.lower() in ["exit", "quit",'end']:
            print("Exiting the assistant. Goodbye!")
            break
        messages.append(HumanMessage(content=user_input))
        response = invoke_model(messages)
        print(response)
        messages.append(AIMessage(content=response))
        