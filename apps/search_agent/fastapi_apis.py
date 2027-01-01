from fastapi import FastAPI
from langserve import add_routes
from agents import agent

app=FastAPI(title="Google Search Agent")

@app.get("/")
def Health():
    return {"Status":"OK"}

add_routes(app,agent,path="/search-agent")

