import os
import json
import wave
import sqlite3
import threading
import tkinter as tk
from tkinter import scrolledtext
import sounddevice as sd
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None

SAMPLE_RATE = 16000
BLOCK_SIZE = 1024
TEMP_FILENAME = "rag_segment.wav"
DB_FILENAME = "interview_analytics.db"

# VAD Tuning Constants (Professional Silence Thresholding)
VAD_ENERGY_THRESHOLD = 0.015  
SILENCE_TIMEOUT_SECONDS = 1.8  

# ==========================================
# 🧠 CONVERSATIONAL MEMORY & SQL LOGGING
# ==========================================
CHAT_HISTORY = [] 

def init_analytics_database():
    """Initializes a local SQLite database file to log performance records over time."""
    try:
        conn = sqlite3.connect(DB_FILENAME)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                transcript TEXT,
                technical_score INTEGER,
                filler_count INTEGER,
                critique TEXT,
                suggested_answer TEXT
            )
        """)
        conn.commit()
        conn.close()
        print("💾 SQLite Analytics Database connected and verified.")
    except Exception as e:
        print(f"❌ SQLite Initialization Error: {e}")

def log_session_to_sql(transcript, score, filler_count, critique, suggested):
    """Inserts a structured interview turn record into the local SQLite database."""
    try:
        conn = sqlite3.connect(DB_FILENAME)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO session_logs (transcript, technical_score, filler_count, critique, suggested_answer)
            VALUES (?, ?, ?, ?, ?)
        """, (transcript, score, filler_count, critique, suggested))
        conn.commit()
        conn.close()
        print("💾 Turn metrics logged successfully to interview_analytics.db")
    except Exception as e:
        print(f"⚠️ SQL Log Write Failure: {e}")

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

def retrieve_relevant_context_semantic(user_transcript: str) -> str:
    """Queries the persistent local ChromaDB vector store for semantic matches."""
    import chromadb
    if not user_transcript.strip() or not client:
        return ""
    try:
        chroma_client = chromadb.PersistentClient(path="./.chroma_db")
        collection = chroma_client.get_collection(name="portfolio_insights")
        query_vector = get_embedding(user_transcript)
        if not query_vector:
            return ""
        results = collection.query(query_embeddings=[query_vector], n_results=2)
        if results and 'documents' in results and results['documents'][0]:
            return " ".join(results['documents'][0])
    except Exception as e:
        print(f"⚠️ Vector DB Retrieval Error: {e}")
    return ""

# ==========================================
# 🎨 MASTER CLASS AUTOMATED HUD OVERLAY GUI
# ==========================================
class InterviewCopilotRAGApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Interview Copilot HUD")
        self.root.geometry("450x630+50+100") 
        
        self.root.overrideredirect(True)       
        self.root.attributes("-topmost", True)  
        self.root.attributes("-alpha", 0.94)    
        self.root.configure(bg="#11111b")       
        
        self.is_monitoring = False
        self.is_processing = False
        self.mic_buffer = []
        self.sys_buffer = []
        self.mic_stream = None
        self.sys_stream = None
        
        self.speech_detected = False
        self.silence_blocks_count = 0
        self.blocks_needed_for_timeout = int(SILENCE_TIMEOUT_SECONDS / (BLOCK_SIZE / SAMPLE_RATE))
        
        self._drag_start_x = 0
        self._drag_start_y = 0
        
        self.build_ui()
        self.root.bind("<Escape>", lambda e: self.minimize_hud())
        
    def build_ui(self):
        self.title_bar = tk.Frame(self.root, bg="#313244", height=30, cursor="fleur")
        self.title_bar.pack(fill=tk.X)
        self.title_bar.bind("<Button-1>", self.start_drag)
        self.title_bar.bind("<B1-Motion>", self.drag_window)
        
        title_lbl = tk.Label(self.title_bar, text="🧠 COPILOT PRODUCTION HUD v4.0", bg="#313244", fg="#cdd6f4", font=("Helvetica", 10, "bold"))
        title_lbl.pack(side=tk.LEFT, padx=10)
        
        close_btn = tk.Button(self.title_bar, text="✕", command=self.root.destroy, bg="#f38ba8", fg="#11111b", bd=0, activebackground="#cca7a7", font=("Helvetica", 9, "bold"), padx=10)
        close_btn.pack(side=tk.RIGHT, fill=tk.Y)
        
        min_btn = tk.Button(self.title_bar, text="—", command=self.minimize_hud, bg="#fab387", fg="#11111b", bd=0, activebackground="#e2c2a4", font=("Helvetica", 9, "bold"), padx=10)
        min_btn.pack(side=tk.RIGHT, fill=tk.Y)

        self.main_frame = tk.Frame(self.root, bg="#11111b", padx=15, pady=10)
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        self.action_btn = tk.Button(
            self.main_frame, text="🎙️ Start Hands-Free Mode", 
            command=self.toggle_monitoring, bg="#a6e3a1", fg="#11111b",
            font=("Helvetica", 11, "bold"), height=2, relief=tk.FLAT, bd=0
        )
        self.action_btn.pack(fill=tk.X, pady=(0, 5))
        
        self.hardware_frame = tk.Frame(self.main_frame, bg="#11111b")
        self.hardware_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.mic_indicator = tk.Label(self.hardware_frame, text="🎙️ AUDIO: OFF", bg="#313244", fg="#a6adc8", font=("Helvetica", 8, "bold"), width=22, pady=2)
        self.mic_indicator.pack(side=tk.LEFT, expand=True, padx=(0, 2))
        
        self.sys_indicator = tk.Label(self.hardware_frame, text="🤖 VAD: SILENT", bg="#313244", fg="#a6adc8", font=("Helvetica", 8, "bold"), width=22, pady=2)
        self.sys_indicator.pack(side=tk.RIGHT, expand=True, padx=(2, 0))
        
        self.status_label = tk.Label(
            self.main_frame, text="Data will auto-log to database upon evaluation.", 
            bg="#11111b", fg="#a6adc8", font=("Helvetica", 8, "italic")
        )
        self.status_label.pack(pady=(0, 8))
        
        tk.Label(self.main_frame, text="📝 LIVE TRANSCRIPT:", bg="#11111b", fg="#89b4fa", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        self.transcript_box = scrolledtext.ScrolledText(self.main_frame, height=3, bg="#1e1e2e", fg="#cdd6f4", font=("Courier", 10), relief=tk.FLAT, bd=0, insertbackground="white")
        self.transcript_box.pack(fill=tk.X, pady=(3, 12))
        
        tk.Label(self.main_frame, text="📊 COPILOT BLUEPRINT INSIGHTS:", bg="#11111b", fg="#f38ba8", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        self.insights_box = scrolledtext.ScrolledText(self.main_frame, bg="#1e1e2e", fg="#cdd6f4", font=("Helvetica", 10), relief=tk.FLAT, bd=0, wrap=tk.WORD)
        self.insights_box.pack(fill=tk.BOTH, expand=True, pady=(3, 5))

    def start_drag(self, event):
        self._drag_start_x = event.x
        self._drag_start_y = event.y

    def drag_window(self, event):
        deltax = event.x - self._drag_start_x
        deltay = event.y - self._drag_start_y
        self.root.geometry(f"+{self.root.winfo_x() + deltax}+{self.root.winfo_y() + deltay}")

    def minimize_hud(self):
        self.root.update_idletasks()
        self.root.overrideredirect(False)
        self.root.iconify()
        self.root.bind("<FocusIn>", lambda e: self.root.overrideredirect(True))

    def toggle_monitoring(self):
        if not self.is_monitoring:
            self.is_monitoring = True
            self.speech_detected = False
            self.silence_blocks_count = 0
            self.mic_buffer = []
            self.sys_buffer = []
            self.action_btn.config(text="🛑 Stop Hands-Free Mode", bg="#f38ba8")
            self.set_ui_status("🎙️ Listening hands-free...", "🎙️ STREAMING", "#a6e3a1", "🤖 SILENT", "#313244", "#a6adc8")
            
            self.recording_thread = threading.Thread(target=self.start_audio_stream, daemon=True)
            self.recording_thread.start()
        else:
            self.is_monitoring = False
            if self.mic_stream:
                try: self.mic_stream.stop(); self.mic_stream.close()
                except: pass
            if self.sys_stream:
                try: self.sys_stream.stop(); self.sys_stream.close()
                except: pass
            self.reset_ui_state("Monitoring Stopped.")

    def set_ui_status(self, status, mic_txt, mic_bg, sys_txt, sys_bg, sys_fg="text"):
        fg_color = "#11111b" if mic_bg != "#313244" else "#a6adc8"
        self.status_label.config(text=status)
        self.mic_indicator.config(text=mic_txt, bg=mic_bg, fg=fg_color)
        self.sys_indicator.config(text=sys_txt, bg=sys_bg, fg="#11111b" if sys_bg != "#313244" else sys_fg)

    def start_audio_stream(self):
        MIC_DEVICE_INDEX = 1        
        LOOPBACK_DEVICE_INDEX = 0    

        def audio_callback(indata, frames, time, status):
            if not self.is_monitoring or self.is_processing: return
            
            self.mic_buffer.append(indata.copy())
            self.sys_buffer.append(indata.copy()) 
            
            rms = np.sqrt(np.mean(indata**2))
            
            if rms > VAD_ENERGY_THRESHOLD:
                if not self.speech_detected:
                    self.speech_detected = True
                    self.root.after(0, self.set_ui_status, "🗣️ Speech detected... recording conversation", "🎙️ STREAMING", "#a6e3a1", "🗣️ TALKING", "#89b4fa")
                self.silence_blocks_count = 0  
            else:
                if self.speech_detected:
                    self.silence_blocks_count += 1
                    if self.silence_blocks_count >= self.blocks_needed_for_timeout:
                        self.is_processing = True
                        self.root.after(0, self.set_ui_status, "🧠 Sentence completion found! Evaluating...", "📥 BUFFERED", "#fab387", "⚡ PROCESSING", "#fab387")
                        threading.Thread(target=self.process_analytics_pipeline, daemon=True).start()

        try:
            self.mic_stream = sd.InputStream(device=MIC_DEVICE_INDEX, callback=audio_callback, channels=1, samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE)
            with self.mic_stream:
                while self.is_monitoring:
                    sd.sleep(100)
        except Exception as e:
            self.is_monitoring = False
            self.root.after(0, self.reset_ui_state, f"Hardware Error: {str(e)}")

    def process_analytics_pipeline(self):
        try:
            min_len = min(len(self.mic_buffer), len(self.sys_buffer))
            if min_len == 0: return
            
            final_mic = np.concatenate(self.mic_buffer[:min_len], axis=0)
            final_sys = np.concatenate(self.sys_buffer[:min_len], axis=0)
            
            self.mic_buffer = []
            self.sys_buffer = []
            self.speech_detected = False
            self.silence_blocks_count = 0
            
            mixed_audio = (final_mic + final_sys) / 2.0
            audio_ints = (mixed_audio * 32767).astype(np.int16)
            
            with wave.open(TEMP_FILENAME, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio_ints.tobytes())
                
            audio_upload = client.files.upload(file=TEMP_FILENAME)
            stt_response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[audio_upload, "Transcribe this audio accurately. Return only the raw transcript text."]
            )
            raw_transcript = stt_response.text.strip()
            
            if not raw_transcript or len(raw_transcript) < 4:
                self.is_processing = False
                self.root.after(0, self.set_ui_status, "🎙️ Listening hands-free...", "🎙️ STREAMING", "#a6e3a1", "🤖 SILENT", "#313244", "#a6adc8")
                return

            retrieved_context = retrieve_relevant_context_semantic(raw_transcript)
            history_context_str = "\n".join([f"Previous Turn: {h}" for h in CHAT_HISTORY]) if CHAT_HISTORY else ""

            generation_config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "filler_words_detected": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
                        "filler_word_count": types.Schema(type=types.Type.INTEGER),
                        "communication_critique": types.Schema(type=types.Type.STRING),
                        "technical_score_out_of_100": types.Schema(type=types.Type.INTEGER),
                        "stronger_alternative_answer": types.Schema(type=types.Type.STRING),
                    },
                    required=["filler_words_detected", "filler_word_count", "communication_critique", "technical_score_out_of_100", "stronger_alternative_answer"],
                ),
            )
            
            system_prompt = f"""You are an advanced interview copilot evaluation agent.
            
            🚫 DISCUSSION HISTORY:
            {history_context_str}
            
            🎯 PORTFOLIO GROUNDING FACTS:
            "{retrieved_context}"
            
            Analyze the audio transcript for clarity and formulate a stellar professional solution framework response."""

            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[audio_upload, system_prompt],
                config=generation_config
            )
            
            data = json.loads(response.text)
            data['exact_transcript'] = raw_transcript
            
            # Asynchronously log records to SQLite database layer 
            log_session_to_sql(
                transcript=data['exact_transcript'],
                score=data['technical_score_out_of_100'],
                filler_count=data['filler_word_count'],
                critique=data['communication_critique'],
                suggested=data['stronger_alternative_answer']
            )

            CHAT_HISTORY.append(f"Q/A: {raw_transcript} | Suggested Output: {data['stronger_alternative_answer']}")
            if len(CHAT_HISTORY) > 3: CHAT_HISTORY.pop(0)

            try: client.files.delete(name=audio_upload.name)
            except: pass
            
            self.root.after(0, self.update_display, data)
            
        except Exception as e:
            self.root.after(0, self.set_ui_status, f"Error: {str(e)}", "🎙️ ERROR", "#f38ba8", "🤖 RECOVERY", "#f38ba8")
            self.is_processing = False
        finally:
            if os.path.exists(TEMP_FILENAME):
                try: os.remove(TEMP_FILENAME)
                except: pass

    def update_display(self, data):
        self.transcript_box.delete("1.0", tk.END)
        self.transcript_box.insert(tk.END, data['exact_transcript'])
        
        insights_text = f"📈 TECHNICAL SCORE: {data['technical_score_out_of_100']}/100\n"
        insights_text += f"🛑 FILLER WORDS: {data['filler_word_count']} {data['filler_words_detected']}\n\n"
        insights_text += f"💡 CRITIQUE:\n{data['communication_critique']}\n\n"
        insights_text += f"🚀 PERSONALIZED BLUEPRINT ANSWER:\n{data['stronger_alternative_answer']}\n"
        
        self.insights_box.delete("1.0", tk.END)
        self.insights_box.insert(tk.END, insights_text)
        
        self.is_processing = False
        self.set_ui_status("🎙️ Listening hands-free...", "🎙️ STREAMING", "#a6e3a1", "🤖 SILENT", "#313244", "#a6adc8")

    def reset_ui_state(self, status_msg):
        self.action_btn.config(text="🎙️ Start Hands-Free Mode", state=tk.NORMAL, bg="#a6e3a1")
        self.set_ui_status(f"Status: {status_msg}", "🎙️ AUDIO: OFF", "#313244", "🤖 VAD: SILENT", "#313244", "#a6adc8")

if __name__ == "__main__":
    init_analytics_database()
    root = tk.Tk()
    app = InterviewCopilotRAGApp(root)
    root.mainloop()