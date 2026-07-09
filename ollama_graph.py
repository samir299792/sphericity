import os
import fitz  # PyMuPDF
from docx import Document
from dotenv import load_dotenv

from instructor import Mode
from fast_graphrag import GraphRAG
from fast_graphrag._llm import OpenAILLMService, OpenAIEmbeddingService

load_dotenv()

# --- PARAMETERS ---
DATA_DIR = "data"
WORKING_DIR = "./policy_graph_ollama"

DOMAIN = (
    "Analyze Circularity Assessment Protocol (CAP) reports to extract information about how plastic flows through "
    "communities, based on the seven spokes of the CAP model: input, community, material and product design, use, "
    "collection, end of cycle, and leakage. Focus on the role of policies, economics, and governance in shaping these flows. "
    "Identify key stakeholders such as governments, NGOs, and industry groups, and highlight their influence on plastic "
    "management and leakage prevention. Structure the information to enable city-specific and cross-city comparisons."
)

EXAMPLE_QUERIES = [
    "What is the highest average weight of product packaging in Pune?",
    "What are common stakeholder concerns across interviews in Chennai?",
    "Can you draft specific policy recommendations or outreach strategies to implement based on these reports?",
    "What are the opportunities identified for optimizing circularity in these reports?",
    "Can you draft a community workshop outline for the people in these cities?"
]

ENTITY_TYPES = [
    "City", "Input", "Community", "Product Design", "Use", "Collection",
    "End of Cycle", "Leakage", "Opportunities", "Stakeholder Interview", "Economic Factor"
]

# --- PDF/DOCX Extractors ---
def extract_text_from_pdf(path):
    return "\n".join(page.get_text() for page in fitz.open(path))

def extract_text_from_docx(path):
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_text:
                parts.append(" | ".join(row_text))
    return "\n".join(parts)

# --- MAIN ---
def main():
    # LLM via Ollama (mistral)
    llm_service = OpenAILLMService(
        model="mistral",
        base_url="http://localhost:11434/v1",
        api_key="dummy-key",
        mode=Mode.JSON,
        client="openai"
    )

    # Embedding via Ollama (mxbai-embed-large)
    embedding_service = OpenAIEmbeddingService(
        model="mxbai-embed-large",
        base_url="http://localhost:11434/v1",  # Ollama handles both via /v1
        api_key="dummy-key",
        embedding_dim=1024,  # Correct for mxbai-embed-large
        client="openai"
    )

    # GraphRAG init
    grag = GraphRAG(
        working_dir=WORKING_DIR,
        domain=DOMAIN,
        example_queries="\n".join(EXAMPLE_QUERIES),
        entity_types=ENTITY_TYPES,
        config=GraphRAG.Config(
            llm_service=llm_service,
            embedding_service=embedding_service
        )
    )

    # Ingest files
    corpus = {}
    for filename in os.listdir(DATA_DIR):
        if filename.endswith((".pdf", ".docx")):
            city = filename.replace(".pdf", "").replace(".docx", "").replace("_", " ").strip()
            path = os.path.join(DATA_DIR, filename)
            try:
                if filename.endswith(".pdf"):
                    text = extract_text_from_pdf(path)
                else:
                    text = extract_text_from_docx(path)
                tagged = f"This report is about {city}.\n\n{text}"
                corpus[city] = tagged
                print(f"✅ Ingested: {city}")
            except Exception as e:
                print(f"❌ Failed: {filename} → {e}")

    if corpus:
        grag.insert(
            [f"{k}: {v}" for k, v in corpus.items()],
            metadata=[{"id": k} for k in corpus.keys()]
        )
        print("📦 Graph construction complete.")
    else:
        print("⚠️ No files ingested.")

    # 🔍 Example query
    query = "What do we know about product packaging weights in Pune?"
    result = grag.query(query)
    print(f"\n🔎 Query: {query}\n📌 Answer: {result.answer}")

if __name__ == "__main__":
    main()
