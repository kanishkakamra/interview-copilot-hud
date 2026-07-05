import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
AUDIO_FILE = "test_recording.wav"

if not os.path.exists(AUDIO_FILE):
    print(f"❌ Error: '{AUDIO_FILE}' not found. Record your voice first!")
    exit(1)

print("🧠 Streaming audio payload to Gemini Interview Analytics Engine...")

try:
    # 1. Upload the audio file container
    audio_upload = client.files.upload(file=AUDIO_FILE)
    
   # 2. Configure Gemini to return structured JSON data (UPDATED CLASS NAME HERE)
    generation_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "exact_transcript": types.Schema(type=types.Type.STRING),
                "filler_words_detected": types.Schema(
                    type=types.Type.ARRAY, 
                    items=types.Schema(type=types.Type.STRING)
                ),
                "filler_word_count": types.Schema(type=types.Type.INTEGER),
                "communication_critique": types.Schema(type=types.Type.STRING),
                "technical_score_out_of_100": types.Schema(type=types.Type.INTEGER),
                "stronger_alternative_answer": types.Schema(type=types.Type.STRING),
            },
            required=[
                "exact_transcript", "filler_words_detected", 
                "filler_word_count", "communication_critique", 
                "technical_score_out_of_100", "stronger_alternative_answer"
            ],
        ),
    )

    # 3. Prompt the model with specific operational instructions
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=[
            audio_upload,
            """Analyze this interview practice audio recording carefully. 
            Identify any filler words (like 'um', 'uh', 'like', 'basically', 'so yeah'). 
            Evaluate the technical accuracy of the answer provided, score it out of 100, 
            and write a powerful, concise alternative answer that mentions key engineering concepts 
            the speaker should have included to sound like a senior engineer."""
        ],
        config=generation_config
    )

    # 4. Parse the clean JSON object coming back from the model
    analytics_data = json.loads(response.text)

    print("\n📊 ===== INTERVIEW COPILOT METRICS =====")
    print(f"📝 Transcript: \"{analytics_data['exact_transcript']}\"")
    print(f"🛑 Filler Words Found: {analytics_data['filler_words_detected']} ({analytics_data['filler_word_count']} total)")
    print(f"📈 Technical Score: {analytics_data['technical_score_out_of_100']}/100")
    print(f"\n💡 Communication Feedback:\n{analytics_data['communication_critique']}")
    print(f"\n🚀 Senior Engineer Blueprint Answer:\n{analytics_data['stronger_alternative_answer']}")
    print("=========================================\n")

    # 5. Clean up cloud files
    client.files.delete(name=audio_upload.name)

except Exception as e:
    print(f"❌ Analytics run failed: {e}")