import os, time, json, logging, requests
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
from openai import OpenAI
from utils import extract_text_from_pdf, count_tokens, chunk_text
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", 3500))
MAX_RESPONSE_TOKENS = int(os.getenv("MAX_RESPONSE_TOKENS", 1000))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chatbot")

class AdvancedChatbot:
    def __init__(self):
        self.model = MODEL
        self.max_context_tokens = MAX_CONTEXT_TOKENS
        self.max_response_tokens = MAX_RESPONSE_TOKENS
        self.histories_dir = Path("backend/histories")
        self.histories_dir.mkdir(exist_ok=True, parents=True)
        self.kb_docs_dir = Path("data/kb_docs")
        self.kb_docs_dir.mkdir(exist_ok=True, parents=True)

        self.system_prompt = "You are an advanced AI assistant. Answer clearly, adapt to user's level."
        self.history = [{"role": "system", "content": self.system_prompt, "ts": time.time()}]

        # Knowledge Base
        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.kb_index, self.kb_docs, self.kb_metas = None, [], []
        self.stats = {"total_tokens": 0, "queries_answered": 0, "kb_searches": 0, "web_searches": 0}

        self.load_kb_documents()

    def load_kb_documents(self):
        for file in self.kb_docs_dir.glob("*"):
            text = ""
            if file.suffix.lower() == ".pdf":
                text = extract_text_from_pdf(file)
            elif file.suffix.lower() in [".txt", ".md", ".json"]:
                text = file.read_text(encoding="utf-8", errors="ignore")
            if text:
                chunks = chunk_text(text, max_tokens=500)
                for i, chunk in enumerate(chunks):
                    self.kb_docs.append(chunk)
                    self.kb_metas.append({"source": str(file.name), "chunk_id": i, "file_type": file.suffix.lower()})
        if self.kb_docs:
            self.rebuild_index()
            logger.info(f"Loaded {len(self.kb_docs)} KB chunks")

    def rebuild_index(self):
        if not self.kb_docs: return
        embeddings = self.embed_model.encode(self.kb_docs)
        self.kb_index = NearestNeighbors(n_neighbors=min(5, len(embeddings)), metric="cosine")
        self.kb_index.fit(embeddings)

    def search_knowledge(self, query, top_k=3):
        if not self.kb_index: return []
        query_emb = self.embed_model.encode([query])
        distances, indices = self.kb_index.kneighbors(query_emb, n_neighbors=min(top_k, len(self.kb_docs)))
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({"content": self.kb_docs[idx], "source": self.kb_metas[idx]["source"],
                            "similarity": 1 - distances[0][i], "chunk_id": self.kb_metas[idx]["chunk_id"]})
        self.stats["kb_searches"] += 1
        return results

    def web_search_fallback(self, query):
        try:
            resp = requests.get("https://api.duckduckgo.com/", params={"q": query, "format": "json"})
            data = resp.json()
            result = {"abstract": data.get("AbstractText", ""), "source": "DuckDuckGo"}
            self.stats["web_searches"] += 1
            return result if result["abstract"] else None
        except: return None

    def call_openai(self, messages, temperature=0.7):
        try:
            api_messages = [{"role": msg["role"], "content": msg["content"]} for msg in messages]
            response = client.chat.completions.create(
                model=self.model,
                messages=api_messages,
                max_tokens=self.max_response_tokens,
                temperature=temperature
            )
            reply = response.choices[0].message.content
            tokens_used = response.usage.total_tokens if response.usage else 0
            self.stats["total_tokens"] += tokens_used
            self.stats["queries_answered"] += 1
            return reply
        except Exception as e:
            logger.error(f"OpenAI call failed: {e}")
            return "Sorry, I'm having technical issues."

    def chat(self, user_input, temperature=0.7):
        self.history.append({"role": "user", "content": user_input, "ts": time.time()})
        context_parts = []

        kb_results = self.search_knowledge(user_input)
        if kb_results:
            context_parts.append("**Knowledge Base Results:**")
            for result in kb_results[:2]:
                context_parts.append(f"Source: {result['source']}\n{result['content'][:300]}...")

        if not kb_results:
            web_result = self.web_search_fallback(user_input)
            if web_result:
                context_parts.append("**Web Info:**")
                context_parts.append(f"Summary: {web_result['abstract']}")

        if context_parts:
            context_msg = "\n\n".join(context_parts)
            self.history.insert(1, {"role":"system","content":f"Additional context:\n{context_msg}","ts":time.time()})

        self._trim_conversation()
        reply = self.call_openai(self.history, temperature)
        self.history.append({"role":"assistant","content":reply,"ts":time.time()})

        if context_parts and len(self.history) > 2: self.history.pop(1)
        return {"reply": reply, "tokens_used": self.stats["total_tokens"]}

    def _trim_conversation(self):
        total_tokens = sum(count_tokens(msg["content"], self.model) for msg in self.history)
        while total_tokens > self.max_context_tokens and len(self.history) > 4:
            for i in range(1,len(self.history)-2):
                if self.history[i]["role"]=="user" and self.history[i+1]["role"]=="assistant":
                    self.history.pop(i)
                    self.history.pop(i)
                    break
            else:
                if len(self.history)>2: self.history.pop(1)
            total_tokens = sum(count_tokens(msg["content"], self.model) for msg in self.history)

    def save_conversation(self, title=None):
        filename = f"{title.replace(' ','_') if title else 'conv'}_{int(time.time())}.json"
        path = self.histories_dir / filename
        with open(path,"w",encoding="utf-8") as f:
            json.dump({"metadata":{"title":title or "Conversation","saved_at":time.time(),"stats":self.stats.copy(),"message_count":len(self.history)-1},"history":self.history},f,indent=2)
        return str(path)
