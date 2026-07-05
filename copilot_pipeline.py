import os
import json
import wave
import sys
import sounddevice as sd
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Initialization and Core Configuration
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    print("❌ Error: GEMINI_API_KEY not found in your environment setup.")
    exit(1)

client = genai.Client(api_key=API_KEY)

SAMPLE_RATE = 16000
BLOCK_SIZE = 1024
CHANNELS = 1
TEMP_FILENAME = "live_interview_segment.wav"

audio_buffer = []

def audio_callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    audio_buffer.append(indata.copy())
    
    # Live visualizer meter
    volume_norm = np.linalg.norm(indata) * 10
    meter = "█" * int(volume_norm)
    sys.stdout.write(f"\r🎙️ LISTENING... [{meter:<40}]")
    sys.stdout.flush()

print("\n🚀 ===== INTERVIEW COPILOT ACTIVE =====")
print("Speak clearly. Press CTRL+C when you finish your answer to get instant analysis.")
print("=======================================\n")

try:
    # 2. Open live hardware audio recording stream
    with sd.InputStream(callback=audio_callback, channels=CHANNELS, samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE):
        while True:
            sd.sleep(100)
            
except KeyboardInterrupt:
    print("\n\n⏱️ Answer completed! Processing audio frames...")
    
    if len(audio_buffer) == 0:
        print("❌ Error: No audio captured.")
        exit(1)
        
    # 3. Compile and save the audio locally
    final_audio = np.concatenate(audio_buffer, axis=0)
    audio_ints = (final_audio * 32767).astype(np.int16)
    
    with wave.open(TEMP_FILENAME, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_ints.tobytes())

    print("🧠 Submitting segment directly to Gemini Analytics...")

    # 4. Request Structured Evaluation from Gemini
    try:
        audio_upload = client.files.upload(file=TEMP_FILENAME)
        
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

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[
                audio_upload,
                "Analyze this speech segment. Enforce strict JSON metrics output."
            ],
            config=generation_config
        )

        analytics_data = json.loads(response.text)

        # 5. Output Clean Metrics Dashboard to the User
        print("\n📊 ===== INSTANT METRICS FEEDBACK =====")
        print(f"📝 You Said: \"{analytics_data['exact_transcript']}\"")
        print(f"🛑 Filler Words: {analytics_data['filler_words_detected']} ({analytics_data['filler_word_count']} count)")
        print(f"📈 Performance Score: {analytics_data['technical_score_out_of_100']}/100")
        print(f"\n💡 Critique:\n{analytics_data['communication_critique']}")
        print(f"\n🚀 Suggested Professional Answer:\n{analytics_data['stronger_alternative_answer']}")
        print("=========================================\n")

        # Cleanup remote cloud file cache
        client.files.delete(name=audio_upload.name)
        
    except Exception as api_err:
        print(f"❌ Analysis failed: {api_err}")