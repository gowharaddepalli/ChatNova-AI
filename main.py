from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from chatbot import AdvancedChatbot

bot = AdvancedChatbot()
app = FastAPI(title="Advanced AI Chatbot")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

class ChatRequest(BaseModel):
    message: str

@app.get("/")
async def root():
    return {"message": "Chatbot API running"}

@app.post("/chat")
async def chat(req: ChatRequest):
    reply = bot.chat(req.message)
    return {"reply": reply}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
