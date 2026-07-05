import sounddevice as sd
import numpy as np
import sys

# Configuration settings
SAMPLE_RATE = 16000  # Standard scientific speech rate (16kHz)
BLOCK_SIZE = 1024    # Number of audio frames per buffer chunk

def audio_callback(indata, frames, time, status):
    """
    This function gets automatically triggered by your microphone hardware
    every time a new chunk of sound data (block) is ready.
    """
    if status:
        print(status, file=sys.stderr)
        
    # Calculate the Root Mean Square (RMS) to determine the audio volume level
    volume_norm = np.linalg.norm(indata) * 10
    volume_level = int(volume_norm)
    
    # Create a dynamic string visualizer bar to display inside the terminal
    meter = "█" * volume_level
    
    # Print the live meter over the exact same line using the carriage return (\r)
    sys.stdout.write(f"\rVolume Level: [{meter:<50}] {volume_level}")
    sys.stdout.flush()

print("🎙️ Initializing audio connection pipeline...")
print("Say something into your mic to test the sound levels! Press CTRL+C to stop.")

# Open an active streaming capture context from your input mic device
try:
    with sd.InputStream(callback=audio_callback, channels=1, samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE):
        while True:
            # Keep the main loop alive while the background audio thread records
            sd.sleep(100)
except KeyboardInterrupt:
    print("\n\n🛑 Audio stream stopped successfully.")
except Exception as e:
    print(f"\n❌ Pipeline failed to start: {e}")