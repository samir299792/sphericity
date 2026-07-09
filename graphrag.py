import os
import fitz  # PyMuPDF
from docx import Document  # python-docx
from fast_graphrag import GraphRAG
from dotenv import load_dotenv
load_dotenv()


# ---- SETUP PARAMETERS ----
DATA_DIR = "data"
WORKING_DIR = "./policy_graph"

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
    " What are the opportunities identified for optimizing circularity in these reports?",
    "Can you draft a community workshop outline for the people in these cities? "
]

ENTITY_TYPES = ["City", "Input", "Community", "Product Design", "Use", "Collection", "End of Cycle", "Leakage" , "Opportunities", "Stakeholder Interview", "Economic Factor"]


# ---- FILE EXTRACTION FUNCTIONS ----
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    return "\n".join(page.get_text() for page in doc)

def extract_text_from_docx(docx_path):
    doc = Document(docx_path)
    text_parts = []
    
    # Extract paragraphs
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            text_parts.append(paragraph.text)
    
    # Extract tables
    for table in doc.tables:
        for row in table.rows:
            row_text = []
            for cell in row.cells:
                if cell.text.strip():
                    row_text.append(cell.text.strip())
            if row_text:
                text_parts.append(" | ".join(row_text))
    
    return "\n".join(text_parts)


# ---- MAIN ----
def main():
    grag = GraphRAG(
        working_dir=WORKING_DIR,
        domain=DOMAIN,
        example_queries="\n".join(EXAMPLE_QUERIES),
        entity_types=ENTITY_TYPES
    )

    # Collect all documents first so we can do a single bulk insert with metadata
    corpus = {}

    for filename in os.listdir(DATA_DIR):
        if filename.endswith(".pdf") or filename.endswith(".docx"):
            city_name = filename.replace(".pdf", "").replace(".docx", "").replace("_", " ").strip()
            file_path = os.path.join(DATA_DIR, filename)
            print(f"📄 Ingesting {city_name}")
            try:
                if filename.endswith(".pdf"):
                    raw_text = extract_text_from_pdf(file_path)
                else:  # .docx
                    raw_text = extract_text_from_docx(file_path)
                
                city_tagged_text = f"This report is about {city_name}.\n\n{raw_text}"
                # Store in corpus for bulk insertion later
                corpus[city_name] = city_tagged_text
            except Exception as e:
                print(f"❌ Failed to process {filename}: {e}")

    # Perform a single insert with documents and metadata in the desired format
    if corpus:
        grag.insert(
            [f"{title}: {text}" for title, text in corpus.items()],
            metadata=[{"id": title} for title in corpus.keys()]
        )
    else:
        print("⚠️ No documents were ingested; skipping graph insertion.")
        
    print("✅ All files ingested and unified graph created.")

    # Example cross-city query
    query = "What do we know about product packaging weights in Pune?"
    # result = grag.query(query)
    # print(f"\n🔍 Query: {query}\n📌 Answer:\n{result.response}")

if __name__ == "__main__":
    main()