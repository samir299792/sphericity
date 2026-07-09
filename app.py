from flask import Flask, request, render_template, jsonify, Response, stream_with_context, redirect, url_for, session, send_from_directory
import logging
import faiss
import numpy as np
import json
from collections import defaultdict
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI
import requests
import os
import fitz  # PyMuPDF
from dotenv import load_dotenv
import sqlite3
from datetime import datetime
import csv, pathlib
import hashlib
from authlib.integrations.flask_client import OAuth

# ---------------------------------------------------------------------
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s %(message)s')

# ===== GOOGLE OAUTH SETUP =====
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")

try:
    from authlib.integrations.flask_client import OAuth
    oauth = OAuth(app)
    oauth.register(
        name='google',
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
        client_kwargs={'scope': 'openid email profile'}
    )
except Exception as _:
    oauth = None

# ===== AUTH HELPERS (must be defined before any route decorators use them) =====
from functools import wraps

def current_user_id():
    uid = session.get('user', {}).get('sub') if session.get('user') else None
    return str(uid).strip() if uid is not None else None

def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not current_user_id():
            return redirect(url_for('index'))
        return func(*args, **kwargs)
    return wrapper

# ===== DATABASE SETUP =====
class ConversationDB:
    def __init__(self, db_path="conversations.db"):
        self.db_path = db_path
        self.init_database()
    
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_database(self):
        """Initialize the database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check if conversations table exists and needs migration
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='conversations'")
        table_exists = cursor.fetchone() is not None
        
        if table_exists:
            # Check column type
            cursor.execute("PRAGMA table_info(conversations)")
            cols = {row[1]: row[2] for row in cursor.fetchall()}
            
            if 'user_id' in cols and cols.get('user_id') != 'TEXT':
                # Need to rebuild table with correct type
                logging.warning(f"[DB] Rebuilding conversations table (user_id is {cols.get('user_id')}, need TEXT)")
                
                # Create new table with correct schema
                cursor.execute('''
                    CREATE TABLE conversations_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        title TEXT NOT NULL DEFAULT 'New Chat',
                        user_id TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                
                # Copy data, converting user_id to TEXT
                cursor.execute("SELECT id, title, user_id, created_at, updated_at FROM conversations")
                for row in cursor.fetchall():
                    row_id, title, uid, created, updated = row
                    # Convert numeric to string
                    uid_str = None
                    if uid is not None:
                        uid_str = f"{uid:.0f}" if isinstance(uid, (float, int)) else str(uid)
                    cursor.execute(
                        "INSERT INTO conversations_new (id, title, user_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                        (row_id, title, uid_str, created, updated)
                    )
                
                # Drop old table and rename new one
                cursor.execute("DROP TABLE conversations")
                cursor.execute("ALTER TABLE conversations_new RENAME TO conversations")
                logging.info("[DB] Successfully rebuilt conversations table with TEXT user_id")
        else:
            # Create fresh table with correct schema
            cursor.execute('''
                CREATE TABLE conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL DEFAULT 'New Chat',
                    user_id TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            logging.info("[DB] Created conversations table")
        
        # Create messages table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                model TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
            )
        ''')

        # Create local users table for email/password auth (hashed passwords)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE,
                password_hash TEXT,
                first_name TEXT,
                last_name TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        # Ensure unique index on email exists (older SQLite may miss UNIQUE when table cloned)
        try:
            cursor.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email)')
        except Exception:
            pass

        # Ensure columns exist for older DBs
        try:
            cursor.execute("PRAGMA table_info(users)")
            ucols = {row[1] for row in cursor.fetchall()}
            if 'first_name' not in ucols:
                cursor.execute("ALTER TABLE users ADD COLUMN first_name TEXT")
            if 'last_name' not in ucols:
                cursor.execute("ALTER TABLE users ADD COLUMN last_name TEXT")
            if 'password_hash' not in ucols:
                cursor.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
        except Exception:
            pass

        conn.commit()
        conn.close()
    
    def create_conversation(self, title="New Chat", user_id: str | None = None):
        """Create a new conversation"""
        conn = self._connect()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO conversations (title, user_id, created_at, updated_at) 
            VALUES (?, ?, ?, ?)
        ''', (title, str(user_id).strip() if user_id is not None else None, datetime.now(), datetime.now()))
        
        conversation_id = cursor.lastrowid
        logging.info(f"[DB] create_conversation user_id={user_id} title={title!r} -> id={conversation_id}")
        conn.commit()
        conn.close()
        
        return conversation_id
    
    def get_conversations(self, user_id: str | None = None):
        """Get all conversations with their latest message preview"""
        conn = self._connect()
        cursor = conn.cursor()
        
        if user_id:
            cursor.execute('''
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       (SELECT content FROM messages m WHERE m.conversation_id = c.id ORDER BY created_at LIMIT 1) as first_message
                FROM conversations c
                WHERE c.user_id = ?
                  AND EXISTS (SELECT 1 FROM messages m2 WHERE m2.conversation_id = c.id)
                ORDER BY c.updated_at DESC
            ''', (user_id,))
        else:
            cursor.execute('''
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       (SELECT content FROM messages m WHERE m.conversation_id = c.id ORDER BY created_at LIMIT 1) as first_message
                FROM conversations c
                ORDER BY c.updated_at DESC
            ''')
        
        conversations = []
        for row in cursor.fetchall():
            conversations.append({
                'id': row['id'],
                'title': row['title'],
                'created_at': row['created_at'],
                'updated_at': row['updated_at'],
                'first_message': row['first_message']
            })
        
        conn.close()
        logging.info(f"[DB] get_conversations user_id={user_id} -> {len(conversations)} rows")
        return conversations
    
    def get_conversation(self, conversation_id):
        """Get a specific conversation with all its messages"""
        conn = self._connect()
        cursor = conn.cursor()
        
        # Get conversation details
        cursor.execute('SELECT id, title, user_id, created_at, updated_at FROM conversations WHERE id = ?', (conversation_id,))
        conversation = cursor.fetchone()
        
        if not conversation:
            conn.close()
            return None
        
        # Get all messages for this conversation
        cursor.execute('''
            SELECT role, content, model, created_at 
            FROM messages 
            WHERE conversation_id = ? 
            ORDER BY created_at
        ''', (conversation_id,))
        
        messages = []
        for row in cursor.fetchall():
            messages.append({
                'role': row['role'],
                'content': row['content'],
                'model': row['model'],
                'created_at': row['created_at']
            })
        
        conn.close()
        logging.info(f"[DB] get_conversation id={conversation_id} -> {'found' if conversation else 'missing'}")
        
        return {
            'id': conversation['id'],
            'title': conversation['title'],
            'user_id': conversation['user_id'],
            'created_at': conversation['created_at'],
            'updated_at': conversation['updated_at'],
            'messages': messages
        }
    
    def update_conversation_title(self, conversation_id, title):
        """Update conversation title"""
        conn = self._connect()
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE conversations 
            SET title = ?, updated_at = ? 
            WHERE id = ?
        ''', (title, datetime.now(), conversation_id))
        
        affected = cursor.rowcount
        conn.commit()
        conn.close()
        logging.info(f"[DB] update_title id={conversation_id} title={title!r} affected={affected}")
        return affected
    
    def delete_conversation(self, conversation_id):
        """Delete a conversation and all its messages"""
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM conversations WHERE id = ?', (conversation_id,))
        affected = cursor.rowcount
        conn.commit()
        conn.close()
        logging.info(f"[DB] delete_conversation id={conversation_id} affected={affected}")
        return affected
    
    def add_message(self, conversation_id, role, content, model=None):
        """Add a message to a conversation"""
        conn = self._connect()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO messages (conversation_id, role, content, model, created_at) 
            VALUES (?, ?, ?, ?, ?)
        ''', (conversation_id, role, content, model, datetime.now()))
        
        # Update conversation's updated_at timestamp
        cursor.execute('''
            UPDATE conversations 
            SET updated_at = ? 
            WHERE id = ?
        ''', (datetime.now(), conversation_id))
        
        affected = cursor.rowcount
        conn.commit()
        conn.close()
        logging.info(f"[DB] add_message conversation_id={conversation_id} role={role} len={len(content)} affected={affected}")
    
    def auto_title_conversation(self, conversation_id, first_message):
        """Auto-generate a title based on the first message"""
        # Simple auto-title logic - take first few words
        words = first_message.split()[:5]
        auto_title = ' '.join(words)
        if len(auto_title) > 50:
            auto_title = auto_title[:47] + "..."
        
        self.update_conversation_title(conversation_id, auto_title)
        return auto_title

# Initialize database
db = ConversationDB()

# Initialize OpenAI client from environment (no hardcoded keys)
# Note: OPENAI_ORGANIZATION must be set manually (find at platform.openai.com/settings/organization/general)
openai_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    organization=os.getenv("OPENAI_ORGANIZATION")
)
# Ollama configuration
OLLAMA_BASE_URL = "http://0.0.0.0:11434"  # Default Ollama URL
OLLAMA_MODEL = "mistral"  # Change this to whatever model you have in Ollama

# ------------------- SETUP PARAMETERS GRAPH RAG ---------------

custom_system_prompt = """
You are a Circularity Assessment Protocal (CAP) domain expert. Answer with cited facts from the provided context only.
Use clear headings and short paragraphs. If something is missing, say so.
---Conversation History---
{history}
---Knowledge Base---
{context_data}
---Response Rules---
- Target format and length: {response_type}
"""
# Configure where your LightRAG server is running. Default to local dev.
LIGHTRAG_URL = os.getenv("LIGHTRAG_URL", "http://localhost:9621")
_LIGHTRAG_API_KEY = os.getenv("LIGHTRAG_API_KEY")
_LIGHTRAG_HEADERS = {"X-API-Key": _LIGHTRAG_API_KEY} if _LIGHTRAG_API_KEY else {}

def lightrag_query(
    question: str,
    mode: str = "global",                 # "naive" | "local" | "global" | "hybrid" | "mix" | "bypass"
    response_type: str = "Multiple Paragraphs"  ,     # e.g., "Multiple Paragraphs" | "Bullet Points" | "Single Paragraph"
    top_k: int | None = None,             # KG entities/relations to retrieve
    chunk_top_k: int | None = None,       # direct chunk (vector) retrieval count
    system_prompt: str | None = None,     # <-- your custom system prompt
    temperature: float | None = None,     # per-request override (if supported)
    history: list[dict] | None = None,    # [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}]
    history_turns: int | None = None,     # how many turns to include server-side
    timeout: int = 180,
    extra: dict | None = None,            # any additional fields you want to try
):
    """Call LightRAG Server's /query and return (answer_text, meta_dict)."""
    payload = {"query": question, "mode": mode}
    if response_type is not None: payload["response_type"] = response_type
    if top_k is not None:         payload["top_k"] = top_k
    if chunk_top_k is not None:   payload["chunk_top_k"] = chunk_top_k
    if system_prompt is not None: payload["system_prompt"] = system_prompt
    if temperature is not None:   payload["temperature"] = temperature
    if history:                   payload["conversation_history"] = history  # common name
    if history_turns is not None: payload["history_turns"] = history_turns
    if extra:                     payload.update(extra)

    try:
        resp = requests.post(f"{LIGHTRAG_URL}/query",
                             json=payload, headers=_LIGHTRAG_HEADERS, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        answer = (data.get("answer") or data.get("response") or
                  data.get("text") or data.get("output") or "")
        refs = data.get("references") or data.get("refs") or data.get("citations")
        print(answer)
        return answer, {"raw": data, "references": refs, "payload": payload}
    except Exception as e:
        return "", {"error": str(e), "payload": payload}


# LightRAG: using external server via REST; no local GraphRAG object needed.
# ------------------------------ SETUP PARAMETERS VECTOR RAG -----------------------------

# Mapping from filenames to display names (city names)
FILENAME_TO_CITY = {
    "ann_arbor.pdf": "Ann Arbor",
    "aruba.pdf": "Aruba",
    "athens.pdf": "Athens",
    "atlanta.pdf": "Atlanta",
    "bangkok.pdf": "Bangkok",
    "blytheville.pdf": "Blytheville",
    "cantho.pdf": "Can Tho",
    "cape_girardeau.pdf": "Cape Girardeau",
    "chennai.pdf": "Chennai",
    "dar_es_salaam.pdf": "Dar es Salaam",
    "dominica.pdf": "Dominica",
    "floridakeys.pdf": "Florida Keys",
    "hanoi.pdf": "Hanoi",
    "hawaiian.pdf": "Hawaiian",
    "hilo.pdf": "Hilo",
    "jekyllisland.pdf": "Jekyll Island",
    "maldives.pdf": "Maldives",
    "manila.pdf": "Manila",
    "melaka.pdf": "Melaka",
    "miami.pdf": "Miami",
    "minneapolis.pdf": "Minneapolis",
    "mumbai.pdf": "Mumbai",
    "namdinh.pdf": "Nam Dinh",
    "panamacity.pdf": "Panama City",
    "pittsburgh.pdf": "Pittsburgh",
    "pune.pdf": "Pune",
    "salvador.pdf": "Salvador",
    "sanantonio.pdf": "San Antonio",
    "santafe.pdf": "Santa Fe",
    "santiago.pdf": "Santiago",
    "sea_to_source.pdf": "Sea to Source",
    "semarang.pdf": "Semarang",
    "seychelles.pdf": "Seychelles",
    "surat.pdf": "Surat",
    "timorleste.pdf": "Timor Leste",
    "vicksburg.pdf": "Vicksburg",
    "DETRITUS Report.pdf": "DETRITUS Report",
    "EPA Region 4 Tifton Georgetown Cherokee.pdf": "EPA Region 4 Report",
    "JAMBECK Report CAP to Reduce Plastic Pollution.pdf": "Jambeck Report",
    "JAMBECK Supplemental Materials.pdf": "Jambeck Supplemental",
    "MADDALENE Report CAP to Prevent Plastic Pollution.pdf": "Maddalene Report",
    "maddalene_dissertation.docx.pdf": "Maddalene Dissertation",
    "Pittsburgh Construction and Demolition C&D.pptx.pdf": "Pittsburgh C&D Report",
    "Youngblood Report.pdf": "Youngblood Report"
}

# Initialize as None - will be loaded on first use to avoid startup hang
faiss_index = None
chunks = []
model = None
cross_encoder = None

def load_models():
    """Lazy load models on first use to avoid threading issues at startup"""
    global faiss_index, chunks, model, cross_encoder
    if model is None:
        logging.info("Loading FAISS index and models...")
        faiss_index = faiss.read_index("index/faiss.index")
        with open("index/chunks.json") as f:
            chunks = json.load(f)
        # Embedding model for initial recall
        model = SentenceTransformer("all-MiniLM-L6-v2")
        # Light cross-encoder for semantic re-ranking (few ms per chunk)
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
        logging.info("Models loaded successfully!")

def retrieve_context(query: str, top_k: int = 40, rerank_k: int = 12):
    """Two-stage retrieval: FAISS recall then cross-encoder re-rank."""
    load_models()  # Ensure models are loaded
    # 1) vector recall
    query_vec = model.encode([query])
    D, I = faiss_index.search(np.array(query_vec), k=top_k)
    candidates = [chunks[i] for i in I[0]]

    # 2) semantic re-rank – pairwise [query, text]
    pairs = [[query, c["text"]] for c in candidates]
    scores = cross_encoder.predict(pairs)

    reranked = [c for _, c in sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)]
    return reranked[:rerank_k]

# Group retrieved chunks by source
def group_chunks_by_source(chunks):
    """Group retrieved chunks by their source file while keeping full chunk metadata."""
    grouped = defaultdict(list)
    for chunk in chunks:
        grouped[chunk['source']].append(chunk)  # keep full dict so we still have page info
    return grouped

# ------------------------------ PROMPTING ------------------------------

# Routing function using OpenAI
def route_query(query):
    prompt = f"""
    You are a routing assistant. Decide, based on the user query, whether it should be handled by a VECTOR-based RAG retrieval (precise facts, numeric data, tables, quotes from the text) or a GRAPH-based RAG retrieval (insights, comparisons across documents/cities, semantic relationships).

    Query: {query}

    Answer with just one word: VECTOR or GRAPH
    """

    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1,
            temperature=0.0
        )
        decision = response.choices[0].message.content.strip().upper()
        print(f"Routing decision: {decision}")
        return decision if decision in ["VECTOR", "GRAPH"] else "VECTOR"
    except Exception as e:
        print(f"Router failed: {e}")
        return "VECTOR"

# Format prompt for VectorRAG (OPENAI) (chat format)
def format_prompt_openai(user_input, context, history):
    messages = [
        {
            "role": "system", 
            "content": """You are a helpful assistant analyzing CAP (Circularity Assessment Protocol) policy reports about waste management and circular economy practices in various cities. Answer questions based only on the provided context from these reports. Be specific and cite relevant data when available. Format your response with clear paragraph breaks between different points or topics for better readability, use of bullet points and numbering is encouraged.

Citations MUST include the source city/location name and page number in parentheses right after the cited information, e.g., (Atlanta, p. 12) or (Timor Leste, p. 5). Use the city name provided in the context, NOT the filename.
IF/WHEN users ask for visualizations, charts, or plots, generate JavaScript code using Plotly.js in code blocks like this, and try to offer insights about the table (don't discuss the code itself -- the audience is non-technical):
```javascript
const data = [{
    x: ['Category 1', 'Category 2'],
    y: [value1, value2],
    type: 'bar'
}];
const layout = {title: 'Chart Title'};
Plotly.newPlot('plotDiv', data, layout);
```

IF creating tables, you can use pipe-separated format or HTML table tags and format it properly so it can be parsed correctly (e.g. only one header column in a table)"""
        }
    ]
    
    # Add conversation history (last 20 turns to maintain context while managing token limits)
    # Each turn = 1 user message + 1 assistant response, so 20 turns = ~10 exchanges
    for turn in history[-20:]:
        messages.append({
            "role": turn["role"],
            "content": turn["content"]
        })
    
    logging.info(f"[PROMPT] Added {len(history[-20:])} history messages to prompt")
    
    # Add current question with context
    messages.append({
        "role": "user",
        "content": f"""Based on the following information from CAP (Circularity Assessment Protocal) policy reports, please answer my question, filtering out irrelevant information if it is present. Please organize your response with clear paragraph breaks between different points or ideas.
        Make sure your answer is well-evidenced from examples, and cite the report it belonged to by referring to it within the text (e.g. "the CAP report for City X states..."):

Context:
{context}

Question: {user_input}"""
    })
    
    return messages

# Format prompt for VectorRAG Ollama (text format)
def format_prompt_ollama(user_input, context, history):
    # Build conversation history as text (last 20 turns for consistency)
    history_text = ""
    for turn in history[-20:]:
        history_text += f"{turn['role'].capitalize()}: {turn['content']}\n"
    
    prompt = f"""You are a helpful assistant analyzing CAP (Circularity Assessment Protocol) policy reports about waste management and circular economy practices in various cities. Answer questions based only on the provided context from these reports. Be specific and cite relevant data when available. Format your response with clear paragraph breaks between different points, use of bullet points and numbering is encouraged.

Citations MUST include the source filename and page number in parentheses right after the cited information, e.g., (atlanta.pdf, p. 12).

When users ask for visualizations, charts, or plots, generate JavaScript code using Plotly.js in code blocks.

Context from CAP reports:
{context}

{history_text}
User: {user_input}
Assistant:"""
    
    return prompt

# ------------------------------ FUNCTION CALLS ------------------------------

# Query OpenAI GPT-4o-mini
def query_openai_llm(messages, max_toks=500):
    """Wrapper for OpenAI chat completion with adjustable max_tokens (default 500)."""
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=max_toks,
            temperature=0.3,
            top_p=0.9
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"OpenAI API error: {e}")
        return "I apologize, but I'm having trouble processing your request with OpenAI right now. Please try again."

def query_openai_llm_stream(messages, max_toks=500):
    """Streaming wrapper for OpenAI chat completion."""
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=max_toks,
            temperature=0.3,
            top_p=0.9,
            stream=True
        )
        return response
    except Exception as e:
        print(f"OpenAI API error: {e}")
        return None

# Query Ollama
def query_ollama_llm(prompt):
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "num_predict": 500
                }
            },
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get("response", "No response generated").strip()
        else:
            print(f"Ollama API error: {response.status_code} - {response.text}")
            return "I apologize, but I'm having trouble processing your request with Ollama right now. Please try again."
            
    except Exception as e:
        print(f"Ollama connection error: {e}")
        return "I apologize, but I couldn't connect to Ollama. Please make sure Ollama is running and try again."

# Main LLM query function that routes to the appropriate model
def query_llm(user_input, context, history, model_choice="gpt"):
    if model_choice == "gpt":
        messages = format_prompt_openai(user_input, context, history)
        return query_openai_llm(messages, max_toks=700), "GPT-4o-mini"
    elif model_choice == "ollama":
        prompt = format_prompt_ollama(user_input, context, history)
        return query_ollama_llm(prompt), f"Ollama ({OLLAMA_MODEL})"
    else:
        return "Invalid model choice", "Error"

# ------------------------------ MULTI-RAG SYNTHESIS ------------------------------

# ------------------------------ LOGGING SETUP ------------------------------

LOG_FILE = "llm_debug_logs.csv"

# Ensure log file exists and has header
if not pathlib.Path(LOG_FILE).exists():
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "question",
            "vector_chunks",
            "vector_prompt",
            "vector_answer",
            "graph_answer",
            "synthesis_prompt",
            "final_answer",
        ])


def append_log_row(row_values):
    """Safely append a list of values to the CSV log file.
    If the file is empty (e.g. user cleared it manually) re-write the header first so
    downstream CSV readers work correctly.
    """
    header = [
        "timestamp",
        "question",
        "vector_chunks",
        "vector_prompt",
        "vector_answer",
        "graph_answer",
        "synthesis_prompt",
        "final_answer",
    ]

    path = pathlib.Path(LOG_FILE)
    need_header = (not path.exists()) or path.stat().st_size == 0

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(header)
        writer.writerow(row_values)


def synthesize_responses(user_question, graph_answer, vector_answer):
    """Combine answers from LightRAG and VectorRAG into a single cohesive reply. Returns (answer, prompt_messages)."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert assistant for the University of Georgia who has a team dedicated to crafting CAP (Circularity Assessment Protocal) reports, and they want "
                "to get insights from their collection of reports and insights. You will be merging insights coming from two different retrieval pipelines. "
                "You will receive: (1) an answer generated using a graph-based RAG system and (2) an answer generated "
                "using a vector-based RAG system. Your task is to produce a single, concise, well-structured reply to "
                "the original user question, integrating the strongest, and most well-evidenced points from both answers. Where the two answers "
                "overlap, merge them smoothly; where they diverge, briefly note the discrepancy and provide the most "
                "reliable insight. Use clear paragraph breaks, bullets or numbering where helpful, and cite any specific "
                "data or examples from cities and policies within the paragraphs, citing each with the format (filename, p. N). Make sure the answer is well-evidenced from examples. Add uncertainty qualifiers if needed. "
                "If the user asks for a visualization, chart, or table, and either answer provides it, please include it in the response. "
                "Please make NO mention of the pipelines or the data sources, this is a non-technical audience. Have a line break before and after headers in the answer."
            ),
        },
        {
            "role": "user",
            "content": (
                f"User question:\n{user_question}\n\n"  # original question
                f"Answer from LightRAG:\n{graph_answer}\n\n"
                f"Answer from VectorRAG:\n{vector_answer}\n\n"
                "Please provide the final, correctly formatted, combined answer below:"
            ),
        },
    ]
    synthesis_answer = query_openai_llm(messages, max_toks=900)
    return synthesis_answer, messages

# ===== SPA AND STATIC ASSETS =====
import pathlib as _pathlib
_FRONTEND_DIST = _pathlib.Path(__file__).resolve().parent / "frontend" / "dist"

def _serve_spa():
    return send_from_directory(_FRONTEND_DIST, "index.html")

@app.route("/assets/<path:filename>")
def assets(filename):
    return send_from_directory(_FRONTEND_DIST / "assets", filename)

# ===== CONVERSATION MANAGEMENT ROUTES =====

@app.route("/conversations", methods=["GET"])
@login_required
def get_conversations():
    """Get all conversations for current user"""
    uid = current_user_id()
    logging.info(f"[API] GET /conversations uid={uid}")
    conversations = db.get_conversations(uid)
    return jsonify({"conversations": conversations})

@app.route("/conversations", methods=["POST"])
@login_required
def create_conversation():
    """Create a new conversation"""
    data = request.json
    title = data.get("title", "New Chat")
    uid = current_user_id()
    conversation_id = db.create_conversation(title, user_id=uid)
    logging.info(f"[API] POST /conversations uid={uid} -> id={conversation_id}")
    return jsonify({"conversation_id": conversation_id})

@app.route("/conversations/<int:conversation_id>", methods=["GET"])
@login_required
def get_conversation(conversation_id):
    """Get a specific conversation with all messages"""
    uid = current_user_id()
    logging.info(f"[API] GET /conversations/{conversation_id} uid={uid}")
    conversation = db.get_conversation(conversation_id)
    # Ownership check: only allow owner (or legacy rows without user_id)
    owner = conversation and conversation.get('user_id')
    if conversation and owner and owner != current_user_id():
        return jsonify({"error": "Forbidden"}), 403
    if not conversation:
        return jsonify({"error": "Conversation not found"}), 404
    
    return jsonify(conversation)

@app.route("/conversations/<int:conversation_id>", methods=["PUT"])
@login_required
def update_conversation(conversation_id):
    """Update conversation title"""
    # Ownership check
    convo = db.get_conversation(conversation_id)
    if convo and convo.get('user_id') and convo['user_id'] != current_user_id():
        return jsonify({"error": "Forbidden"}), 403
    data = request.json
    title = data.get("title")
    
    if not title:
        return jsonify({"error": "Title is required"}), 400
    
    affected = db.update_conversation_title(conversation_id, title)
    logging.info(f"[API] PUT /conversations/{conversation_id} title={title!r} affected={affected}")
    return jsonify({"success": True})

@app.route("/conversations/<int:conversation_id>", methods=["DELETE"])
@login_required
def delete_conversation(conversation_id):
    """Delete a conversation"""
    convo = db.get_conversation(conversation_id)
    if convo and convo.get('user_id') and convo['user_id'] != current_user_id():
        return jsonify({"error": "Forbidden"}), 403
    affected = db.delete_conversation(conversation_id)
    logging.info(f"[API] DELETE /conversations/{conversation_id} affected={affected}")
    return jsonify({"success": True})

@app.route("/conversations/<int:conversation_id>/messages", methods=["POST"])
@login_required
def add_message(conversation_id):
    """Add a message to a conversation"""
    convo = db.get_conversation(conversation_id)
    uid = current_user_id()
    
    if not convo:
        logging.warning(f"[API] Conversation {conversation_id} not found")
        return jsonify({"error": "Conversation not found"}), 404
    
    # Ownership check: allow if user_id matches OR if user_id is NULL (legacy)
    convo_user = convo.get('user_id')
    if convo_user is not None and str(convo_user) != str(uid):
        logging.warning(f"[API] Ownership mismatch: convo.user_id={convo_user!r} vs current={uid!r}")
        return jsonify({"error": "Forbidden"}), 403
    
    data = request.json
    role = data.get("role")
    content = data.get("content")
    model = data.get("model")
    
    if not role or not content:
        return jsonify({"error": "Role and content are required"}), 400
    
    db.add_message(conversation_id, role, content, model)
    logging.info(f"[API] Saved {role} message to conversation {conversation_id}")
    
    # Auto-generate title if this is the first user message
    conversation = db.get_conversation(conversation_id)
    if (role == "user" and conversation and 
        len([m for m in conversation['messages'] if m['role'] == 'user']) == 1):
        db.auto_title_conversation(conversation_id, content)
    
    return jsonify({"success": True})

# ------------------------------ AUTH ROUTES ------------------------------
@app.route("/")
def index():
    return _serve_spa()

def _hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode('utf-8')).hexdigest()

@app.route('/register', methods=['GET', 'POST'])
def register_local():
    if request.method == 'GET':
        return _serve_spa()
    data = request.form or request.json or {}
    email = (data.get('email') or '').strip().lower()
    password = data.get('password') or ''
    first_name = (data.get('first_name') or '').strip()
    last_name = (data.get('last_name') or '').strip()
    if not email or not password:
        return jsonify({"error": "Email and password required"}), 400
    conn = sqlite3.connect(db.db_path)
    cursor = conn.cursor()
    # Defensive: check existence before insert to avoid confusing generic IntegrityError
    cursor.execute("SELECT id FROM users WHERE lower(email) = ?", (email,))
    if cursor.fetchone():
        conn.close()
        return jsonify({"error": "Email already registered"}), 400
    # Detect legacy 'name' NOT NULL column and insert a value if present
    cursor.execute("PRAGMA table_info(users)")
    user_cols = {row[1] for row in cursor.fetchall()}
    full_name = (first_name + (' ' + last_name if last_name else '')).strip() or email.split('@')[0]
    try:
        if 'name' in user_cols:
            cursor.execute(
                "INSERT INTO users (email, password_hash, first_name, last_name, name, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (email, _hash_password(password), first_name, last_name, full_name, datetime.now())
            )
        else:
            cursor.execute(
                "INSERT INTO users (email, password_hash, first_name, last_name, created_at) VALUES (?, ?, ?, ?, ?)",
                (email, _hash_password(password), first_name, last_name, datetime.now())
            )
        conn.commit()
    except sqlite3.IntegrityError as e:
        logging.warning(f"[AUTH] IntegrityError on register for {email}: {e}")
        conn.close()
        return jsonify({"error": "Email already registered"}), 400
    except Exception as e:
        logging.error(f"[AUTH] Unexpected error on register for {email}: {e}")
        conn.close()
        return jsonify({"error": "Registration failed"}), 500
    conn.close()
    return redirect(url_for('index'))

@app.route('/login', methods=['GET', 'POST'])
def login_local():
    if request.method == 'GET':
        return _serve_spa()
    data = request.form or request.json or {}
    email = (data.get('email') or '').strip().lower()
    password = data.get('password') or ''
    conn = sqlite3.connect(db.db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT id, email, password_hash, first_name, last_name FROM users WHERE email = ?", (email,))
    row = cursor.fetchone()
    conn.close()
    if not row or row[2] != _hash_password(password):
        return jsonify({"error": "Invalid email or password"}), 401
    # Set session similarly to Google path
    display_name = ((row[3] or '') + (' ' + row[4] if row[4] else '')).strip() or row[1].split('@')[0]
    session['user'] = {
        'sub': f"local:{row[0]}",
        'email': row[1],
        'name': display_name,
        'picture': None
    }
    return redirect(url_for('chat'))

@app.route('/login/google')
def login_google():
    if oauth is None:
        return jsonify({"error": "OAuth not configured"}), 500
    redirect_uri = url_for('auth_google_callback', _external=True)
    # Generate and store a nonce for OIDC validation
    nonce = os.urandom(16).hex()
    session['oidc_nonce'] = nonce
    return oauth.google.authorize_redirect(redirect_uri, nonce=nonce)

@app.route('/auth/callback')
def auth_google_callback():
    if oauth is None:
        return redirect(url_for('index'))
    token = oauth.google.authorize_access_token()
    userinfo = None
    try:
        # Validate ID token using the stored nonce (required by some Authlib versions)
        nonce = session.get('oidc_nonce')
        userinfo = oauth.google.parse_id_token(token, nonce=nonce)
    except TypeError:
        # Older/newer versions may not require explicit nonce; try without
        try:
            userinfo = oauth.google.parse_id_token(token)
        except Exception:
            userinfo = None
    except Exception:
        userinfo = None

    # Fallback to userinfo endpoint if ID token parsing failed
    if not userinfo:
        try:
            resp = oauth.google.get('userinfo')
            if resp.ok:
                userinfo = resp.json()
        except Exception:
            userinfo = None

    # Cleanup nonce
    session.pop('oidc_nonce', None)

    if not userinfo:
        return redirect(url_for('index'))

    # Normalize
    session['user'] = {
        'sub': userinfo.get('sub') or userinfo.get('id'),
        'email': userinfo.get('email'),
        'name': userinfo.get('name') or userinfo.get('given_name') or userinfo.get('email'),
        'picture': userinfo.get('picture')
    }
    return redirect(url_for('chat'))

@app.route('/logout')
def logout_route():
    session.pop('user', None)
    return redirect(url_for('index'))

@app.route('/me')
def me():
    if not current_user_id():
        return jsonify({"authenticated": False}), 200
    u = session['user']
    return jsonify({
        "authenticated": True,
        "sub": u.get('sub'),
        "email": u.get('email'),
        "name": u.get('name'),
        "picture": u.get('picture')
    })

# Route to the main chat interface - SPA loads here; auth checked via /me in React
@app.route("/chat")
def chat():
    return _serve_spa()

@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.json
        user_input = data["message"]
        model_choice = data.get("model", "gpt")  # Model for the VectorRAG LLM stage
        conversation_id = data.get("conversation_id")
        
        # Load conversation history from database if conversation_id exists
        history = []
        if conversation_id:
            conversation = db.get_conversation(conversation_id)
            if conversation and conversation.get('messages'):
                # Convert database messages to history format for OpenAI
                history = [{"role": msg["role"], "content": msg["content"]} 
                          for msg in conversation['messages']]
                logging.info(f"[API] Loaded {len(history)} messages from conversation {conversation_id}")
        else:
            # Fallback to client-provided history if no conversation_id
            history = data.get("history", [])
            logging.info(f"[API] Using client-provided history: {len(history)} messages")
        
        # Save user message to database
        if conversation_id:
            try:
                convo = db.get_conversation(conversation_id)
                owner = convo and convo.get('user_id')
                if not owner or owner == current_user_id():
                    db.add_message(conversation_id, 'user', user_input, None)
                    logging.info(f"[API] Saved user message to conversation {conversation_id}")
            except Exception as e:
                logging.warning(f"[API] Failed to persist user message: {e}")

        # ------------------ Run VectorRAG pipeline (sole pipeline) ------------------
        retrieved = retrieve_context(user_input)
        grouped = group_chunks_by_source(retrieved)

        structured_context = ""
        for source, chunk_list in grouped.items():
            # Get display name for the source
            display_name = FILENAME_TO_CITY.get(source, source.replace('.pdf', '').replace('_', ' ').title())
            structured_context += f"\n[Source: {display_name}]\n"
            for chunk in chunk_list[:3]:
                page_tag = f"(p. {chunk.get('page')}) " if chunk.get('page') else ""
                structured_context += f"- {page_tag}{chunk['text'].strip()}\n"

        # Build and keep vector prompt for logging
        logging.info(f"[API] Building prompt with {len(history)} history messages for question: {user_input[:50]}...")
        vector_prompt_messages = format_prompt_openai(user_input, structured_context, history)
        vector_response, vector_model_used = query_openai_llm(vector_prompt_messages, max_toks=700), "GPT-4o-mini"
        final_answer = vector_response

        # ---- CSV LOGGING ----
        from datetime import datetime as _dt

        append_log_row([
            _dt.utcnow().isoformat(),
            user_input,
            structured_context.replace("\n", "\\n"),
            " | ".join([m["role"] + ": " + m["content"][:200].replace("\n", " ") for m in vector_prompt_messages]),
            vector_response,
            "",
            " | ".join([m["role"] + ": " + m["content"][:200].replace("\n", " ") for m in vector_prompt_messages]),
            final_answer,
        ])

        # Aggregate sources (only vector currently provides granular chunks)
        # Include page numbers and display names for citation tracking
        sources = [{
            "source": chunk['source'], 
            "display_name": FILENAME_TO_CITY.get(chunk['source'], chunk['source'].replace('.pdf', '').replace('_', ' ').title()),
            "text": chunk['text'], 
            "page": chunk.get('page')
        } for chunk in retrieved[:8]]

        # Persist assistant reply server-side to ensure availability after reload
        try:
            if conversation_id:
                convo = db.get_conversation(conversation_id)
                owner = convo and convo.get('user_id')
                if not owner or owner == current_user_id():
                    db.add_message(conversation_id, 'assistant', final_answer, 'Vector → GPT-4o-mini')
        except Exception as _e:
            logging.warning(f"[API] Failed to persist assistant message (non-stream): {_e}")

        return jsonify({
            "response": final_answer,
            "model_used": "Vector → GPT-4o-mini",
            "sources": sources
        })
        
    except Exception as e:
        print(f"Error processing request: {e}")
        return jsonify({ 
            "response": "Sorry, I encountered an error processing your request. Please try again.",
            "model_used": "Error",
            "sources": []
        })

@app.route("/ask_stream", methods=["POST"])
def ask_stream():
    def generate():
        try:
            import time
            data = request.json
            user_input = data["message"]
            model_choice = data.get("model", "gpt")
            conversation_id = data.get("conversation_id")
            
            # Load conversation history from database if conversation_id exists
            history = []
            if conversation_id:
                conversation = db.get_conversation(conversation_id)
                if conversation and conversation.get('messages'):
                    # Convert database messages to history format for OpenAI
                    history = [{"role": msg["role"], "content": msg["content"]} 
                              for msg in conversation['messages']]
                    logging.info(f"[API] Loaded {len(history)} messages from conversation {conversation_id}")
            else:
                # Fallback to client-provided history if no conversation_id
                history = data.get("history", [])
                logging.info(f"[API] Using client-provided history: {len(history)} messages")
            
            # Save user message to database
            if conversation_id:
                try:
                    convo = db.get_conversation(conversation_id)
                    owner = convo and convo.get('user_id')
                    if not owner or owner == current_user_id():
                        db.add_message(conversation_id, 'user', user_input, None)
                        logging.info(f"[API] Saved user message to conversation {conversation_id}")
                except Exception as e:
                    logging.warning(f"[API] Failed to persist user message: {e}")

            # Send initial status
            yield f"data: {json.dumps({'type': 'status', 'message': 'Thinking...'})}\n\n"

            # ------------------ Run VectorRAG pipeline (sole pipeline) ------------------
            yield f"data: {json.dumps({'type': 'status', 'message': 'Retrieving relevant context...'})}\n\n"
            retrieved = retrieve_context(user_input)
            grouped = group_chunks_by_source(retrieved)

            structured_context = ""
            for source, chunk_list in grouped.items():
                # Get display name for the source
                display_name = FILENAME_TO_CITY.get(source, source.replace('.pdf', '').replace('_', ' ').title())
                structured_context += f"\n[Source: {display_name}]\n"
                for chunk in chunk_list[:3]:
                    page_tag = f"(p. {chunk.get('page')}) " if chunk.get('page') else ""
                    structured_context += f"- {page_tag}{chunk['text'].strip()}\n"

            # Build and keep vector prompt for logging
            vector_prompt_messages = format_prompt_openai(user_input, structured_context, history)
            yield f"data: {json.dumps({'type': 'status', 'message': 'Analyzing data...'})}\n\n"
            vector_response, vector_model_used = query_openai_llm(vector_prompt_messages, max_toks=900), "GPT-4o-mini"

            # Aggregate sources with page numbers and display names for citation tracking
            sources = [{
                "source": chunk['source'],
                "display_name": FILENAME_TO_CITY.get(chunk['source'], chunk['source'].replace('.pdf', '').replace('_', ' ').title()),
                "text": chunk['text'],
                "page": chunk.get('page')
            } for chunk in retrieved[:8]]

            # Real streaming of the vector-based final answer
            yield f"data: {json.dumps({'type': 'response_start', 'model_used': 'Vector → GPT-4o-mini', 'sources': sources})}\n\n"
            final_answer = ""
            # Measure ONLY the LLM latency (exclude retrieval/building prompt)
            t_llm_start = time.perf_counter()
            stream_response = query_openai_llm_stream(vector_prompt_messages, max_toks=900)
            first_token_time = None
            if stream_response:
                for chunk in stream_response:
                    if chunk.choices[0].delta.content is not None:
                        content = chunk.choices[0].delta.content
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        final_answer += content
                        yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
            else:
                # Fallback
                final_answer = vector_response
                yield f"data: {json.dumps({'type': 'token', 'content': final_answer})}\n\n"

            # ---- CSV LOGGING ----
            from datetime import datetime as _dt
            append_log_row([
                _dt.utcnow().isoformat(),
                user_input,
                structured_context.replace("\n", "\\n"),
                " | ".join([m["role"] + ": " + m["content"][:200].replace("\n", " ") for m in vector_prompt_messages]),
                final_answer,
                "",
                " | ".join([m["role"] + ": " + m["content"][:200].replace("\n", " ") for m in vector_prompt_messages]),
                final_answer,
            ])
            
            # Persist assistant message server-side to avoid client-save race/loss
            try:
                if conversation_id:
                    convo = db.get_conversation(conversation_id)
                    owner = convo and convo.get('user_id')
                    if not owner or owner == current_user_id():
                        db.add_message(conversation_id, 'assistant', final_answer, 'Vector → GPT-4o-mini')
            except Exception as _e:
                logging.warning(f"[API] Failed to persist assistant message server-side: {_e}")

            # Send completion signal
            end_time = time.perf_counter()
            latency_s = None
            if first_token_time is not None:
                latency_s = round(max(first_token_time - t_llm_start, 0.0), 3)
            total_s = round(max(end_time - t_llm_start, 0.0), 3)
            yield f"data: {json.dumps({'type': 'complete', 'latency_s': latency_s, 'total_s': total_s})}\n\n"
            
        except Exception as e:
            print(f"Error processing streaming request: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': 'Sorry, I encountered an error processing your request. Please try again.'})}\n\n"

    return Response(stream_with_context(generate()), mimetype='text/event-stream',
                   headers={'Cache-Control': 'no-cache', 'Connection': 'keep-alive'})

@app.route("/study")
def study():
    # Load study data from log file
    data = []
    expected_fields = [
        "timestamp", "question", "vector_chunks", "vector_prompt",
        "vector_answer", "graph_answer", "synthesis_prompt", "final_answer"
    ]
    try:
        with open(LOG_FILE, newline="", encoding="utf-8") as f:
            sample = f.readline()
            f.seek(0)
            # Determine if header is present
            has_header = sample.lower().startswith("timestamp")
            reader = csv.DictReader(f, fieldnames=None if has_header else expected_fields)
            if not has_header:
                # Skip the first row if we treated it as header when it was actually data
                pass
            for row in reader:
                # Guard against malformed rows
                if not row.get("question"):
                    continue
                data.append({"question": row["question"], "response_type": "LightRAG", "answer": row.get("graph_answer", "")})
                data.append({"question": row["question"], "response_type": "VectorRAG", "answer": row.get("vector_answer", "")})
                data.append({"question": row["question"], "response_type": "Hybrid", "answer": row.get("final_answer", "")})
    except Exception as e:
        print(f"Error loading study data: {e}")
    # Pass the list to the template as a JSON string
    return render_template("study.html", study_data=data)


@app.route("/submit_rating", methods=["POST"])
def submit_rating():
    """Receive a rating payload in the form
    {
        "question": "...",
        "response_type": "LightRAG|VectorRAG|Hybrid",
        "ratings": {
            "relevance": 0.8,
            "accuracy": 0.6,
            "depth": 0.9
        }
    }
    and store each criterion score in the database (one row per criterion).
    """
    data = request.json or {}
    question = data.get("question")
    response_type = data.get("response_type")
    ratings = data.get("ratings", {})

    if not question or not response_type or not isinstance(ratings, dict):
        return jsonify({"error": "Invalid payload"}), 400

    # Validate ratings dynamically (Likert scale expects values between 1 and 5)
    if not ratings:
        return jsonify({"error": "Ratings payload is empty"}), 400

    for crit, score_val in ratings.items():
        try:
            score_float = float(score_val)
        except (ValueError, TypeError):
            return jsonify({"error": f"Invalid score value for {crit}"}), 400

        if not 1 <= score_float <= 5:
            return jsonify({"error": f"Score for {crit} must be between 1 and 5"}), 400

        ratings[crit] = score_float

    conn = sqlite3.connect(db.db_path)
    cursor = conn.cursor()
    # Ensure ratings table has appropriate columns (add if missing)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS ratings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            response_type TEXT,
            criterion TEXT,
            score REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # Try to add missing columns gracefully (SQLite ignores duplicates)
    try:
        cursor.execute("ALTER TABLE ratings ADD COLUMN criterion TEXT")
    except sqlite3.OperationalError:
        pass  # Column already exists
    try:
        cursor.execute("ALTER TABLE ratings ADD COLUMN score REAL")
    except sqlite3.OperationalError:
        pass

    for crit, score_val in ratings.items():
        cursor.execute(
            "INSERT INTO ratings (question, response_type, criterion, score, created_at) VALUES (?, ?, ?, ?, ?)",
            (question, response_type, crit, score_val, datetime.now())
        )
    conn.commit()
    conn.close()

    # -------------------- CSV logging (per-response) --------------------
    RATING_CSV = "ratings_study.csv"
    likert_keys = [f"q{i}" for i in range(1, 16)]

    # Ensure deterministic ordering of responses to avoid bias (1–3)
    resp_map = {"LightRAG": 1, "VectorRAG": 2, "Hybrid": 3}
    response_number = resp_map.get(response_type, "")

    header = [
        "timestamp",
        "question",
        "response_number",
        "response_type",
        *likert_keys,
    ]

    row_dict = {
        "timestamp": datetime.utcnow().isoformat(),
        "question": question,
        "response_number": response_number,
        "response_type": response_type,
    }

    for k in likert_keys:
        row_dict[k] = ratings.get(k, "")

    path_csv = pathlib.Path(RATING_CSV)
    need_header = (not path_csv.exists()) or path_csv.stat().st_size == 0

    with open(RATING_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if need_header:
            writer.writeheader()
        writer.writerow(row_dict)

    return jsonify({"success": True})

# if __name__ == "__main__":
#     app.run(host="0.0.0.0", port=8502, debug=False, use_reloader=False)

if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8502)), debug=False, use_reloader=False)
