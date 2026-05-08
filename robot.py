import os
import pyaudio
import numpy as np
import ollama
import pyttsx3
from openwakeword.model import Model
from faster_whisper import WhisperModel
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# --- CONFIGURATION ---
WAKE_WORD = "alexa" 
STT_MODEL_SIZE = "tiny.en"
VEC_DB_PATH = "./chroma_db"
CHUNK = 1280
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000

# Initialize Models
print("🚀 Loading models... please wait.")
oww_model = Model()
stt_model = WhisperModel(STT_MODEL_SIZE, device="cpu", compute_type="int8")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_db = Chroma(persist_directory=VEC_DB_PATH, embedding_function=embeddings)
engine = pyttsx3.init()

# Setup Audio
pa = pyaudio.PyAudio()
stream = pa.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)

def speak(text):
    print(f"Robot: {text}")
    stream.stop_stream() # Avoid hearing itself
    engine.say(text)
    engine.runAndWait()
    stream.start_stream()
    
    # Flush the buffer of "stale" audio
    while stream.get_read_available() > 0:
        stream.read(CHUNK, exception_on_overflow=False)

def get_answer(question):
    docs = vector_db.similarity_search(question, k=3)
    context = "\n".join([d.page_content for d in docs])
    
    # System prompt helps the LLM be a better speaker
    prompt = f"Context: {context}\n\nUser Question: {question}\n\nInstruction: Answer concisely in 2-3 sentences."
    
    response = ollama.generate(model='qwen2.5:1.5b', prompt=prompt)
    return response['response']

print(f"\n✅ Ready! Say '{WAKE_WORD}'...")

try:
    while True:
        # 1. Continuous Listen for Wake Word
        data = stream.read(CHUNK, exception_on_overflow=False)
        audio_frame = np.frombuffer(data, dtype=np.int16)
        
        # Predict wake word
        prediction = oww_model.predict(audio_frame)

        if prediction[WAKE_WORD] > 0.5:
            print("\n🔔 Wake word detected! Listening...")
            
            # 2. Capture Question with "Silence Detection"
            frames = []
            silent_chunks = 0
            # Record for up to 10 seconds, but stop if 1.5 seconds of silence occurs
            for _ in range(0, int(RATE / CHUNK * 10)):
                audio_chunk = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(audio_chunk)
                
                # Simple RMS calculation for silence detection
                audio_data = np.frombuffer(audio_chunk, dtype=np.int16)
                if np.sqrt(np.mean(audio_data**2)) < 300: # Threshold for "quiet"
                    silent_chunks += 1
                else:
                    silent_chunks = 0
                
                if silent_chunks > 15: # Roughly 1.2 seconds of silence
                    break

            # 3. Transcribe directly from memory (No slow file saving!)
            audio_data = np.frombuffer(b''.join(frames), dtype=np.int16).astype(np.float32) / 32768.0
            segments, _ = stt_model.transcribe(audio_data)
            user_text = " ".join([s.text for s in segments]).strip()
            
            if user_text:
                print(f"You: {user_text}")
                
                # 4. RAG + LLM
                answer = get_answer(user_text)
                
                # 5. Speak Result
                speak(answer)
            else:
                print("...I didn't catch that.")

except KeyboardInterrupt:
    print("\nShutting down...")
finally:
    stream.stop_stream()
    stream.close()
    pa.terminate()
