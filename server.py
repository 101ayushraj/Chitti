# from fastapi import FastAPI,Query
# from backend import chain,load_prompt

# app=FastAPI()

# @app.post('/search')
# def ask_question(question : str=Query(...,description='ask question you want')):
#     result=chain.invoke(question)
#     return {'response':result}