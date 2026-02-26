from fastapi import FastAPI
from pydantic import BaseModel
import requests

app = FastAPI()

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "phi3"


class TripRequest(BaseModel):
    location: str
    days: int
    budget: str


@app.get("/")
def health_check():
    return {"status": "LLM Service Running"}


@app.post("/plan-trip")
def plan_trip(request: TripRequest):

    prompt = f"""
You are an expert travel planner.

Create a detailed {request.days}-day travel itinerary for {request.location}.

Budget: {request.budget}

Include:
- Daily plan
- Food suggestions
- Travel tips
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload)

    if response.status_code == 200:
        ai_text = response.json()["response"]
    else:
        ai_text = "Error generating plan"

    return {
        "location": request.location,
        "itinerary": ai_text
    }
