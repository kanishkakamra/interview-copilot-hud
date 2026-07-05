import sounddevice as sd
import numpy as np
import wave
import sys

# Configuration settings
SAMPLE_RATE = 16000  # 16kHz is the standard for Speech-to-Text engines
BLOCK_SIZE = 1024
CHANNELS = 1         # Mono audio is perfect for voice processing
OUTPUT_FILENAME = "test_recording.wav"

# This list will hold all our raw audio chunk arrays
audio_buffer = []

def audio_callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    
    # 1. Capture the raw chunk data and append a copy to our buffer list
    audio_buffer.append(indata.copy())
    
    # 2. Keep showing the volume meter so we know it's recording live
    volume_norm = np.linalg.norm(indata) * 10
    meter = "█" * int(volume_norm)
    sys.stdout.write(f"\r🔴 Recording Voice... [{meter:<40}]")
    sys.stdout.flush()

print("🎙️ Preparing to record audio container...")
print("Start speaking! Press CTRL+C to finish recording and save the file.")

try:
    with sd.InputStream(callback=audio_callback, channels=CHANNELS, samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE):
        while True:
            sd.sleep(100)
            
except KeyboardInterrupt:
    print("\n\n💾 Processing audio stream and saving file...")
    
    if len(audio_buffer) > 0:
        # 3. Concatenate all separate chunks into a single NumPy array matrix
        final_audio = np.concatenate(audio_buffer, axis=0)
        
        # 4. Convert the float data back into standard 16-bit PCM integer formats
        audio_ints = (final_audio * 32767).astype(np.int16)
        
        # 5. Write the compiled frames directly out to a physical .wav file
        with wave.open(OUTPUT_FILENAME, 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 2 bytes = 16 bits
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_ints.tobytes())
            
        print(f"✅ Success! Your recording has been saved as: '{OUTPUT_FILENAME}'")
    else:
        print("❌ Error: No audio frames collected.")