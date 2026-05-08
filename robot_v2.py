import os
import pyaudio
import numpy as np
import ollama
from piper.voice import PiperVoice
from openwakeword.model import Model
from faster_whisper import WhisperModel
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# --- CONFIGURATION ---
WAKE_WORD = "alexa" 
STT_MODEL_SIZE = "tiny.en"
VEC_DB_PATH = "./chroma_db"
PIPER_MODEL_PATH = "en_US-amy-medium.onnx" 
CHUNK = 1280
RATE = 16000

# 1. Initialize Models
print("🚀 Loading models... Kuzuzangpo la!")
oww_model = Model()
stt_model = WhisperModel(STT_MODEL_SIZE, device="cpu", compute_type="int8")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_db = Chroma(persist_directory=VEC_DB_PATH, embedding_function=embeddings)

# 2. Initialize Piper
voice = PiperVoice.load(PIPER_MODEL_PATH)

# 3. Setup Mic Stream
pa = pyaudio.PyAudio()
stream = pa.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True, frames_per_buffer=CHUNK)

# --- STATE MANAGEMENT ---
is_first_interaction = True

def speak(text):
    """Synthesizes text and dynamically extracts audio from AudioChunk objects."""
    print(f"Robot: {text}")
    stream.stop_stream() 
    
    output_pa = pyaudio.PyAudio()
    out_stream = output_pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=voice.config.sample_rate,
        output=True
    )
    
    for result in voice.synthesize(text):
        audio_data = None
        # Robust extraction: checks common attributes or raw bytes
        if hasattr(result, 'audio'):
            audio_data = result.audio
        elif isinstance(result, bytes):
            audio_data = result
        else:
            # Inspection fallback: find the first byte attribute in the object
            for attr in dir(result):
                val = getattr(result, attr)
                if isinstance(val, (bytes, bytearray)) and not attr.startswith('_'):
                    audio_data = val
                    break
        
        if audio_data:
            out_stream.write(audio_data)
    
    out_stream.stop_stream()
    out_stream.close()
    output_pa.terminate()
    
    stream.start_stream() 
    while stream.get_read_available() > 0:
        stream.read(CHUNK, exception_on_overflow=False)

def get_answer(question):
    docs = vector_db.similarity_search(question, k=3)
    context = "\n".join([d.page_content for d in docs])
    prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer concisely in 2 sentences:"
    response = ollama.generate(model='qwen2.5:1.5b', prompt=prompt)
    return response['response']

print(f"\n✅ System Ready! Say '{WAKE_WORD}'...")

try:
    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        audio_frame = np.frombuffer(data, dtype=np.int16)
        
        if oww_model.predict(audio_frame)[WAKE_WORD] > 0.5:
            # --- LOGIC FOR CONDITIONAL GREETING ---
            if is_first_interaction:
                speak("Kuzuzangpo la, How may I assist you today?")
                is_first_interaction = False # Set to false so it doesn't repeat
            else:
                speak("I am available for further assistance. Please let me know if there is anything else you require.")
            
            print("🔔 Listening...")
            
            # Record Question
            frames = []
            silent_chunks = 0
            for _ in range(0, int(RATE / CHUNK * 10)):
                chunk = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(chunk)
                
                audio_np = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
                if audio_np.size > 0:
                    volume = np.sqrt(np.mean(audio_np**2))
                    if volume < 300: 
                        silent_chunks += 1
                    else:
                        silent_chunks = 0
                if silent_chunks > 20: 
                    break

            # Transcribe and Answer
            audio_data = np.frombuffer(b''.join(frames), dtype=np.int16).astype(np.float32) / 32768.0
            segments, _ = stt_model.transcribe(audio_data)
            user_text = " ".join([s.text for s in segments]).strip()
            
            if user_text:
                print(f"You: {user_text}")
                answer = get_answer(user_text)
                speak(answer)
            else:
                print("...No speech detected.")

except KeyboardInterrupt:
    print("\nStopping...")
finally:
    stream.stop_stream()
    stream.close()
    pa.terminate()
