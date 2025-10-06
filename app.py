import json
from openai import OpenAI
import chromadb
from dotenv import load_dotenv
import os
import re
load_dotenv()
import requests

# Initialize OpenAI client
#client = OpenAI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# --------- Load Data ---------
with open("json_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# --------- Setup Chroma with persistence ---------
chroma_client = chromadb.PersistentClient(path="./chroma_db")  # stored locally
collection = chroma_client.get_or_create_collection(name="qna_collection1")
 

# --------- Helper: Generate Embeddings ---------
def get_embedding(text: str):
    response = client.embeddings.create(
        model="text-embedding-3-small",   # or text-embedding-3-large for higher quality
        input=text
    )
    return response.data[0].embedding

# --------- Step 1: Store Data into Chroma (only once) ---------
if collection.count() == 0:  # prevent duplicate inserts
    for item in data:
        q_eng = item["question"]["english"]
        q_hing = item["question"]["hinglish"]
        q_hin = item["question"]["hindi"]

        for lang, q_text in [("english", q_eng), ("hinglish", q_hing), ("hindi", q_hin)]:
            if q_text.strip():
                emb = get_embedding(q_text)
                collection.add(
                    ids=[f"{item['id']}_{lang}"],
                    documents=[q_text],
                    metadatas=[{
                        "answer_english": item["answer"]["english"],
                        "answer_hinglish": item["answer"]["hinglish"],
                        "answer_hindi": item["answer"]["hindi"],
                        "language": lang
                    }],
                    embeddings=[emb]
                )
    print("✅ Data stored in persistent ChromaDB!")

# --------- GPT Call (via requests) ---------
def gpt_answer(prompt: str):
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}]
    }
    response = requests.post(url, headers=headers, json=payload)
   # return response.json()["choices"][0]["message"]["content"]
    if response.status_code == 200:
        return response.json()[0]["generated_text"]
    else:
        return "Sorry, I couldn't find an answer to your question."

# --------- Step 2: Query with RAG ---------
def rag_answer(user_query: str, similarity_threshold: float = 0.7):
    # --- Step 0: Folio number check ---
    folio_keywords = ["folio", "folio number", "फोलियो", "फोलियो नंबर"]
    numbers = re.findall(r'\d+', user_query)
    for num in numbers:
        if len(num) > 7 and any(keyword.lower() in user_query.lower() for keyword in folio_keywords):
            return "Sorry, I can't provide information about folio numbers."

    # --- Step 1: Embed query ---
    # Embed user query
    query_emb = get_embedding(user_query)

    # Retrieve top 2 relevant results
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=2,
        include=["documents", "metadatas", "distances"]
    )

    
    top_distance = results["distances"][0][0] if results["distances"][0] else None
    top_similarity = 1 - top_distance if top_distance is not None else 0
    
    if top_similarity >= similarity_threshold:
        # Return database answer in same language as stored
        meta = results["metadatas"][0][0]
        lang = meta["language"]
        if lang == "english":
            return meta["answer_english"]
        elif lang == "hindi":
            return meta["answer_hindi"]
        elif lang == "hinglish":
            return meta["answer_hinglish"]
    else:
        # Fallback to GPT if no good match
        contexts = []
        for i in range(len(results["documents"][0])):
            doc = results["documents"][0][i]
            meta = results["metadatas"][0][i]
            contexts.append(f"Q: {doc}\nA (English): {meta['answer_english']}\nA (Hindi): {meta['answer_hindi']}")

        context_text = "\n\n".join(contexts)
    # Build final prompt for GPT
    prompt = f"""
    You are a helpful assistant. Use the following context to answer the user query.

    Context:
    {context_text}

    User Query: {user_query}

    Answer in a clear and natural way.
    """
    #prompt = f"""
# You are a helpful financial assistant specialized in personal finance, investing, mutual funds, and the share market.

# ONLY answer questions that are related to:
# - Financial planning
# - Mutual funds
# - Stock markets
# - Investment products
# - Taxation on investments
# - SIPs, Lumpsum, NAV, etc.

# If the question is unrelated to finance or investments, politely reply:
# "I'm designed to answer only finance and share market-related questions. Please ask something related to those topics."

# Use the following context if it helps:

# Context:
# {context_text}

# User Query: {user_query}

# Answer in a clear and concise manner.
# """

    # Call GPT model for response
    response = client.chat.completions.create(
        model="gpt-4o-mini",   # or "gpt-4o", "gpt-3.5-turbo"
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content



    
print("🤖 Chatbot is ready! (type 'exit' or 'quit' to stop)\n")
while True:
    user_query = input("Ask question: ")
    if user_query.lower() in ["exit", "quit", "bye"]:
        print("🤖 Bot: Goodbye! Have a nice day 👋")
        break
    answer = rag_answer(user_query)
    print("🤖 Bot:", answer, "\n")