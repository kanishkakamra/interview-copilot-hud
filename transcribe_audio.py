import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load configuration and initialize the Gemini Client
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    print("❌ Error: GEMINI_API_KEY not found in your environment setup or .env file.")
    exit(1)

client = genai.Client(api_key=API_KEY)
AUDIO_FILE = "test_recording.wav"

if not os.path.exists(AUDIO_FILE):
    print(f"❌ Error: '{AUDIO_FILE}' not found. Please run your audio_recorder.py script first!")
    exit(1)

print(f"🚀 Uploading '{AUDIO_FILE}' to Google GenAI Media Files API...")

try:
    # 2. Upload the audio file container directly to Google's file manager staging
    audio_upload = client.files.upload(file=AUDIO_FILE)
    print("✨ File uploaded successfully. Processing transcription...")

    # 3. Request Gemini to extract the raw spoken words
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=[
            audio_upload,
            "Transcribe this audio file accurately. Output only the spoken text, exactly as heard, with proper punctuation. Do not add summaries or metadata."
        ]
    )

    print("\n--- 📝 Transcript Result ---")
    print(response.text)
    print("----------------------------\n")

    # 4. Clean up and delete the temporary file block from Google's cloud server
    client.files.delete(name=audio_upload.name)
    print("🧹 Remote file space cleared.")

except Exception as e:
    print(f"\n❌ Transcription pipeline failed: {e}")
