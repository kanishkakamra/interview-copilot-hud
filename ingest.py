import os
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None

# 🏢 Your core engineering and academic milestone dataset
PORTFOLIO_FACTS = [
    "I have strong expertise in UI/UX design, advanced prototyping, and component variants using Figma.",
    "I designed a comprehensive multi-feature College Community App in Figma with event update boards and RSVP tracking navigation.",
    "I built a generative AI prototype for a personalized career advisor application during a hackathon to map skills and recommend optimal paths.",
    "I am highly proficient in Machine Learning, Python, R, SQL, B-Tree indexing layout structures, and low-latency systems engineering.",
    "My long-term professional goal is to work as an AI Architect, design high-throughput systems, and pursue advanced technical studies abroad."
]

def get_embedding(text: str) -> list:
    """Generates a high-dimensional semantic vector using Gemini's text-embedding-004 model."""
    if not client or not text.strip():
        return []
    try:
        response = client.models.embed_content(
            model="text-embedding-004",
            contents=text
        )
        return response.embeddings[0].values
    except Exception as e:
        print(f"❌ Embedding API Error: {e}")
        return []

def initialize_vector_db():
    if not client:
        print("❌ Error: GEMINI_API_KEY not found in your environment variables.")
        return

    print("📦 Initializing local persistent ChromaDB storage...")
    # This creates a physical folder named '.chroma_db' in your directory to store the data
    chroma_client = chromadb.PersistentClient(path="./.chroma_db")
    
    # Create or overwrite the collection index
    try:
        chroma_client.delete_collection(name="portfolio_insights")
    except:
        pass # Collection didn't exist yet, which is completely fine
        
    collection = chroma_client.create_collection(name="portfolio_insights")
    
    print("🧠 Generating high-dimensional embeddings and saving data...")
    for index, fact in enumerate(PORTFOLIO_FACTS):
        vector = get_embedding(fact)
        if vector:
            collection.add(
                embeddings=[vector],
                documents=[fact],
                ids=[f"fact_{index}"]
            )
            print(f"   ✅ Indexed segment {index + 1}/{len(PORTFOLIO_FACTS)}")
            
    print("\n🚀 Production Vector Database successfully compiled and saved locally!")

if __name__ == "__main__":
    initialize_vector_db()