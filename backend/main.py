import json
import os
import sqlite3
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types
from dotenv import load_dotenv
from ingest import CSV_PATH, DB_PATH, load_csv_into_sqlite

load_dotenv()

app = FastAPI(title="Real-Time Legal Matter & Precedent AI Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_ID = "gemini-3.5-flash-lite"
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


class ChatRequest(BaseModel):
    session_id: str
    message: str


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_columns() -> list[str]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(judgments);")
    cols = [row["name"] for row in cursor.fetchall()]
    conn.close()
    return cols


def extract_legal_issues_and_keywords(user_matter: str) -> dict:
    """
    Step 1: Analyze the user's real-time matter or query to extract legal concepts,
    statutes, and search keywords for SQLite precedent lookup.
    """
    extraction_prompt = f"""
    You are a legal intake analyst. Analyze the user's message (which may be a real-time legal dispute/matter OR a direct case question).
    Extract:
    1. "is_realtime_matter": boolean (true if the user describes a real-world situation, dispute, police/government action, or asks what law/precedent applies to a scenario; false if merely asking to list or summarize a named case).
    2. "identified_issues": list of 1-3 concise legal issues (e.g., "Refusal to register FIR", "Eviction without due process").
    3. "search_keywords": list of 4-8 single words or short legal terms to match against a historical judgment database (include synonyms like "FIR", "154", "arrest", "41A", "eviction", "livelihood", "passport", "privacy", "harassment", "reservation", "Article 21", etc.).

    Return strictly valid JSON with keys: is_realtime_matter, identified_issues, search_keywords.

    User Input: {user_matter}
    """

    res = client.models.generate_content(
        model=MODEL_ID,
        contents=extraction_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    try:
        parsed = json.loads(res.text or "{}")
        return {
            "is_realtime_matter": bool(parsed.get("is_realtime_matter", True)),
            "identified_issues": parsed.get("identified_issues", []),
            "search_keywords": [str(k).strip() for k in parsed.get("search_keywords", []) if str(k).strip()],
        }
    except json.JSONDecodeError:
        words = [w.strip(".,?!") for w in user_matter.split() if len(w) > 3]
        return {
            "is_realtime_matter": True,
            "identified_issues": ["General Legal Inquiry"],
            "search_keywords": words[:6],
        }


def retrieve_matching_precedents(keywords: list[str], limit: int = 8) -> list[dict]:
    """
    Step 2: Score and retrieve relevant historical judgments from SQLite across all columns.
    """
    cols = get_columns()
    if not cols:
        return []

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM judgments;")
    all_rows = [dict(r) for r in cursor.fetchall()]
    conn.close()

    if not keywords:
        return all_rows[:limit]

    scored_rows = []
    lowered_keywords = [kw.lower() for kw in keywords]

    for row in all_rows:
        combined_text = " ".join(str(v) for v in row.values()).lower()
        score = 0
        for kw in lowered_keywords:
            if kw in combined_text:
                # Weight exact matches in domain/statutes/scenario higher
                score += 1
                if kw in str(row.get("statutes_sections", "")).lower():
                    score += 2
                if kw in str(row.get("legal_domain", "")).lower():
                    score += 2
                if kw in str(row.get("factual_scenario", "")).lower():
                    score += 1
        if score > 0:
            scored_rows.append((score, row))

    scored_rows.sort(key=lambda item: item[0], reverse=True)
    matched = [item[1] for item in scored_rows[:limit]]

    # Fallback if no keyword matched: return top records so AI can still inspect dataset scope
    return matched if matched else all_rows[:limit]


@app.post("/api/chat")
async def analyze_matter_endpoint(req: ChatRequest):
    if not os.environ.get("GEMINI_API_KEY"):
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured on the server.")

    # 1. Extract legal issues & keywords from real-time matter
    analysis_meta = extract_legal_issues_and_keywords(req.message)

    # 2. Retrieve matching historical judgments from SQLite
    matched_judgments = retrieve_matching_precedents(analysis_meta["search_keywords"])

    # 3. Fetch recent chat history for multi-turn follow-up questions
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT role, message FROM chat_history WHERE session_id = ? ORDER BY id DESC LIMIT 6",
        (req.session_id,),
    )
    history = list(reversed([dict(r) for r in cursor.fetchall()]))

    # 4. Generate precedent-based response grounded strictly in SQLite records
    system_instruction = """
    You are an AI Legal Research Assistant that maps real-time legal matters to historical government judgments in a SQLite database.

    Rules:
    1. Ground your entire legal analysis strictly in the Retrieved Historical Judgments provided below. Never invent case names, citations, or holdings not present in the records.
    2. When the user presents a real-time matter/situation:
       - **Identified Legal Issue(s):** Briefly state the legal issue(s) raised by the user's facts.
       - **Applicable Historical Precedent(s):** Cite the exact `case_title`, `judgment_id`, `year`, and `citation_ref` from the database.
       - **How the Precedent Applies to Your Matter:** Compare the historical `factual_scenario` and `legal_principle` to the user's real-time situation, highlighting relevant statutory protections (`statutes_sections`) and procedural safeguards established by the court.
       - **Dataset Boundary Check:** If the user's real-time matter involves an area of law NOT covered by any judgment in the retrieved records, clearly state that no directly matching precedent exists in the current CSV dataset, and list what domains are available.
    3. End with a single brief note that this is automated precedent research from the dataset, not formal legal counsel.
    """

    prompt = f"""
    Extracted Legal Issues: {json.dumps(analysis_meta["identified_issues"])}
    Search Keywords Used: {json.dumps(analysis_meta["search_keywords"])}

    Retrieved Historical Judgments from SQLite:
    {json.dumps(matched_judgments, indent=2)}

    Recent Conversation History:
    {json.dumps(history, indent=2)}

    User Real-Time Matter / Query:
    {req.message}
    """

    ai_res = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        ),
    )
    reply_text = ai_res.text or ""

    matched_titles = [
        f"{j.get('case_title', 'Unknown')} ({j.get('citation_ref', j.get('judgment_id', ''))})"
        for j in matched_judgments
    ]

    cursor.execute(
        "INSERT INTO chat_history (session_id, role, message, matched_cases) VALUES (?, ?, ?, ?)",
        (req.session_id, "user", req.message, json.dumps(matched_titles)),
    )
    cursor.execute(
        "INSERT INTO chat_history (session_id, role, message, matched_cases) VALUES (?, ?, ?, ?)",
        (req.session_id, "assistant", reply_text, json.dumps(matched_titles)),
    )
    conn.commit()
    conn.close()

    return {
        "reply": reply_text,
        "identified_issues": analysis_meta["identified_issues"],
        "keywords_used": analysis_meta["search_keywords"],
        "matched_cases": matched_titles,
        "records_used": len(matched_judgments),
    }


@app.post("/api/upload-csv")
async def upload_csv_endpoint(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    data = await file.read()
    with open(CSV_PATH, "wb") as f:
        f.write(data)

    try:
        rows_count = load_csv_into_sqlite(CSV_PATH, DB_PATH)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV import failed: {e}")

    return {"message": "SQLite database updated successfully.", "rows_imported": rows_count}


@app.get("/api/judgments")
async def list_all_judgments():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM judgments LIMIT 50;")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return {"judgments": rows}