import os
import random
import pyaudio
import numpy as np
import ollama
import threading
import queue
import tkinter as tk
import math

from piper.voice import PiperVoice
from openwakeword.model import Model
from faster_whisper import WhisperModel
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# =========================
# CONFIGURATION
# =========================
WAKE_WORD = "alexa"
STT_MODEL_SIZE = "tiny.en"
VEC_DB_PATH = "./chroma_db"
PIPER_MODEL_PATH = "en_GB-semaine-medium.onnx"
CHUNK = 1280
RATE = 16000

# =========================
# PHRASES
# =========================
ACKNOWLEDGEMENT_PHRASES = ["Could you kindly confirm if this response was helpful, yes or no la?", "Would you say this addresses your inquiry effectively, yes or no la?"]
CLARIFICATION_PHRASES = ["i'm sorry, i didn't catch that. could you repeat your question la?", "apologies, could you please say that again la?"]
DETAILED_RESPONSE_PHRASES = ["i will explain it in more detail la.", "allow me to clarify further la."]
FOLLOW_UP_PHRASES = ["may i assist you with anything else la?", "do you have any other questions la?"]
GOODBYE_PHRASES = ["you're most welcome. kadrinchey and goodbye la!", "thank you. goodbye la!"]

# =========================
# ANIMATED FACE GUI
# =========================
class ZhiyopFace:
    def __init__(self, root, gui_queue):
        self.root = root
        self.gui_queue = gui_queue
        self.root.attributes("-fullscreen", True)
        self.root.configure(bg='black')
        self.canvas = tk.Canvas(root, bg='black', highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        self.width = root.winfo_screenwidth()
        self.height = root.winfo_screenheight()
        self.eye_color = "#00f2ff"      # Cyan
        self.listen_color = "#ffd700"   # Gold
        self.think_color = "#bc13fe"    # Purple/Neon
        
        self.state = "sleeping" 
        self.blink_active = False
        self.tick = 0 
        
        self.animate()
        self.trigger_blink()
        self.process_queue()

    def draw_eye(self, x, y, w, h, color):
        return self.canvas.create_oval(x-w, y-h, x+w, y+h, fill=color, outline="")

    def animate(self):
        self.canvas.delete("all")
        self.tick += 1
        mid_x, mid_y = self.width // 2, self.height // 2
        gap = 220
        
        current_color = self.eye_color
        render_w, render_h = 140, 140
        offset_y = 0

        if self.state == "sleeping":
            current_color = "#1a1a1a" # Very dim
            render_h = 4 + (math.sin(self.tick * 0.05) * 2)
            render_w = 110
        elif self.state == "thinking":
            current_color = self.think_color
            render_h = 70 + (math.sin(self.tick * 0.2) * 25)
            render_w = render_h
            offset_y = math.cos(self.tick * 0.2) * 25
        elif self.blink_active:
            render_h = 5
            render_w = 140
        elif self.state == "listening":
            current_color = self.listen_color
            pulse = math.sin(self.tick * 0.1) * 15
            render_h = 140 + pulse
            render_w = 140 + pulse
        elif self.state == "speaking":
            render_h = 200 + random.randint(-20, 20)
            render_w = 75 + random.randint(-8, 8)

        self.draw_eye(mid_x - gap, mid_y + offset_y, render_w, render_h, current_color)
        self.draw_eye(mid_x + gap, mid_y - offset_y, render_w, render_h, current_color)
        self.root.after(16, self.animate)

    def trigger_blink(self):
        if self.state in ["neutral", "listening"]:
            self.blink_active = True
            self.root.after(140, self.end_blink)
        self.root.after(random.randint(3000, 7000), self.trigger_blink)

    def end_blink(self):
        self.blink_active = False

    def process_queue(self):
        try:
            while True:
                self.state = self.gui_queue.get_nowait()
        except queue.Empty:
            pass
        self.root.after(100, self.process_queue)

# =========================
# INIT MODELS
# =========================
print("🚀 Loading Zhiyop's Brain... Kuzuzangpo la!")
oww_model = Model()
stt_model = WhisperModel(STT_MODEL_SIZE, device="cpu", compute_type="int8")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_db = Chroma(persist_directory=VEC_DB_PATH, embedding_function=embeddings)
voice = PiperVoice.load(PIPER_MODEL_PATH)

pa = pyaudio.PyAudio()
stream = pa.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True, frames_per_buffer=CHUNK)

# =========================
# LOGIC WRAPPERS
# =========================
def flush_buffer():
    while stream.get_read_available() > 0:
        stream.read(CHUNK, exception_on_overflow=False)

def speak(text, gui_queue):
    print(f"Robot: {text}")
    gui_queue.put("speaking")
    
    stream.stop_stream()
    output_pa = pyaudio.PyAudio()
    out_stream = output_pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=voice.config.sample_rate,
        output=True
    )

    # Use the original data extraction logic that worked for you
    for result in voice.synthesize(text):
        audio_data = None
        if hasattr(result, "audio"): audio_data = result.audio
        elif isinstance(result, (bytes, bytearray)): audio_data = result
        else:
            for attr in dir(result):
                val = getattr(result, attr)
                if isinstance(val, (bytes, bytearray)) and not attr.startswith("_"):
                    audio_data = val
                    break
        if audio_data:
            out_stream.write(audio_data)

    out_stream.stop_stream()
    out_stream.close()
    output_pa.terminate()

    stream.start_stream()
    flush_buffer()
    gui_queue.put("neutral")

def listen_and_transcribe(gui_queue):
    gui_queue.put("listening")
    print("👂 Listening...")
    frames = []
    
    # OPTIMIZATION: Reduced max listen time to 7 seconds and tightened silence detection
    # 16000 / 1280 = 12.5 chunks per second. 
    # 10 chunks of silence = ~0.8 seconds (down from ~1.6s)
    max_listen_chunks = int(RATE / CHUNK * 7) 
    silent_chunks = 0
    silence_threshold = 400 # Slightly increased threshold to ignore background hum
    
    for _ in range(max_listen_chunks):
        chunk = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(chunk)
        
        audio_np = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
        if audio_np.size > 0:
            vol = np.sqrt(np.mean(audio_np**2))
            if vol < silence_threshold: 
                silent_chunks += 1
            else: 
                silent_chunks = 0
        
        # Stop immediately if silence is detected for ~0.8 seconds
        if silent_chunks > 10: 
            break
    
    gui_queue.put("thinking") 
    audio_data = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
    
    # OPTIMIZATION: Added beam_size=1 for faster (though slightly less precise) decoding
    segments, _ = stt_model.transcribe(audio_data, beam_size=1)
    
    text = " ".join([s.text for s in segments]).strip().lower()
    print(f"User: {text}")
    return text

def refine_question(raw_text, gui_queue):
    gui_queue.put("thinking")
    prompt = f"Fix grammar and misheard words, output ONLY corrected sentence: {raw_text}"
    response = ollama.generate(model="qwen2.5:1.5b", prompt=prompt)
    return response["response"].strip().lower().replace('"', "").strip()

def get_answer(question, gui_queue, detailed=False):
    gui_queue.put("thinking")
    # Limit k to ensure the context isn't too large for the 1.5b model to process quickly
    docs = vector_db.similarity_search(question, k=5 if detailed else 3)
    
    if not docs: 
        return "i could not find this information in the provided documents la."
    
    context = "\n".join([d.page_content for d in docs])
    
    prompt = f"""



You are a strict Bhutanese civil service assistant.




RULES:



- Use ONLY context



- DO NOT repeat question



- DO NOT add outside knowledge



- If not found say:



  "i could not find this information in the provided documents la."



- MENTION the chapter number




### Example ###




1. What are the core values I must follow as a civil servant?



Kuzuzangpo la. As per Chapter 3 of the BCSR 2023, a civil servant must uphold integrity,



honesty, loyalty, professionalism, and patriotism while serving the Tsa-Wa-Sum. For accurate application, please verify with your HR Officer or refer to the BCSR 2023.




2. What is my primary responsibility as a civil servant?



Kuzuzangpo la. Your primary responsibility is to serve the Tsa-Wa-Sum with integrity,



professionalism, and accountability while upholding the values of the civil service.



For further clarification, please refer to the BCSR 2023 or consult your HR Officer. 




3. What should I do if I have a conflict of interest?



You must declare the conflict to your supervisor and ensure your decisions remain fair and



unbiased to maintain public trust.



For further guidance, please consult your HR Officer or refer to Chapter 3 of the BCSR 2023.




4. Can I accept gifts from clients or stakeholders?



No, you must not accept gifts or benefits that may influence your decisions or compromise



your integrity.



Please confirm specific situations with your HR Officer or refer to Chapter 3 of the BCSR



2023. 




5. How is my performance evaluated?



Your performance is assessed based on your work output, achievement of targets, and



overall contribution to your agency, as per the performance management system.



For detailed criteria, please refer to Chapter 10 of the BCSR or consult your supervisor.




6. What happens if my performance is not satisfactory?



If performance is unsatisfactory, appropriate measures such as feedback, improvement



plans, or administrative actions may be taken.For proper guidance, please consult your supervisor or HR Officer. 




7. How much annual leave am I entitled to?



Annual leave entitlement is provided as per Chapter 8 of the BCSR 2023,



based on your service conditions and eligibility.



For exact entitlement details, please refer to the BCSR 2023 or consult your HR Officer.




8. Can I accumulate my annual leave?



Yes, annual leave can be accumulated and carried forward, up to a maximum of 30 days.



Any accumulation beyond this limit is not permitted. For confirmation, please refer to the



BCSR 2023 and recent RCSC notifications or consult your HR Officer.




9. Can I carry forward my unused leave to the next year?



Yes, unused annual leave can be carried forward to the following year, subject to a maximum



accumulation of 30 days as leave reserve only.



This leave is not eligible for encashment. For more details, please refer to the BCSR or RCSC



notifications.




10. Will I get payment for unused annual leave?



No, accumulated annual leave is not eligible for monetary compensation or encashment. It



is maintained only as a leave reserve.



For further clarification, please refer to the BCSR 2023 or consult your HR Officer. 




11. I currently have 21 days of accumulated annual leave. If I do not take any leave this



year and earn more leave, what will happen?



A civil servant is entitled to 21 days of annual leave in a financial year. If you do not use your



21 days, it can be carried forward to the next financial year. In that case, you may have up to



42 days (21 carried forward + 21 new entitlement).



However, since the maximum accumulation limit is 30 days, you must ensure that your leave



balance is brought within this limit. Any leave exceeding 30 days may be forfeited if not



availed in time. This rule is not applicable to those in the teaching profession as they are



entitled to paid vacation and 10 days of casual leave.It is therefore advisable to plan and utilize your leave accordingly. For confirmation, please



consult your HR Officer or refer to the BCSR 2023 and relevant RCSC notifications.




12. What support is available for civil servant well-being?



Civil servants are provided with support systems to promote physical, mental, and



professional well-being to ensure a productive work environment.



For available services, please consult your HR Officer or refer to the BCSR 2023.




13. Can I seek help for work-related stress?



Yes, you are encouraged to seek support through your agency’s well-being services or HR



division.



For further assistance, please refer to the BCSR or consult your agency. 




14. What types of misconduct can lead to disciplinary action?



Misconduct such as dishonesty, abuse of authority, negligence, or violation of rules may lead



to disciplinary action.



For detailed provisions, please refer to Chapter 19 of the BCSR 2023. 




### End of Example ###

Context:



{context}




Question:



{question}




Answer:



""" 
    try:
        # Added a smaller prompt footprint by removing repetitive examples to save processing time
        response = ollama.generate(
            model="qwen2.5:1.5b", 
            prompt=prompt,
            options={
                "num_predict": 100,  # Limits output length to prevent runaway generation
                "temperature": 0     # Makes response faster and more deterministic
            }
        )
        return response["response"].strip()
    except Exception as e:
        print(f"Error in get_answer: {e}")
        return "i apologize, my thinking process was interrupted la. please ask again."
# =========================
# MAIN ROBOT THREAD
# =========================
def run_robot(gui_queue):
    print(f"\n✅ System Ready! Say '{WAKE_WORD}'...")
    while True:
        gui_queue.put("sleeping") 
        data = stream.read(CHUNK, exception_on_overflow=False)
        audio_frame = np.frombuffer(data, dtype=np.int16)
        
        if oww_model.predict(audio_frame)[WAKE_WORD] > 0.5:
            speak("kuzuzaangpo la, i am zhiyop. How may i assist you today la?", gui_queue)
            
            session_active = True
            # This will hold our current text to process
            current_raw_input = None 

            while session_active:
                # Only listen if we don't already have a follow-up question to process
                if current_raw_input is None:
                    current_raw_input = listen_and_transcribe(gui_queue)

                if not current_raw_input or len(current_raw_input.split()) < 2:
                    speak(random.choice(CLARIFICATION_PHRASES), gui_queue)
                    current_raw_input = None # Reset to listen again
                    continue
                
                # 1. Process the current input
                current_question = refine_question(current_raw_input, gui_queue)
                print(current_question)
                answer = get_answer(current_question, gui_queue)
                speak(answer, gui_queue)
                
                # 2. Ask for follow-up
                speak(random.choice(FOLLOW_UP_PHRASES), gui_queue)
                follow_raw = listen_and_transcribe(gui_queue)
                
                # 3. Evaluate intent
                intent_prompt = f"Does the user want to ask another question or end? User said: '{follow_raw}'. Reply ONLY 'END' or 'CONTINUE'."
                intent_res = ollama.generate(model="qwen2.5:1.5b", prompt=intent_prompt)
                intent = intent_res["response"].strip().upper()

                if "END" in intent:
                    speak(random.choice(GOODBYE_PHRASES), gui_queue)
                    session_active = False
                    current_raw_input = None
                else:
                    # Feed the follow-up directly into the next iteration without listening again
                    current_raw_input = follow_raw

# =========================
# EXECUTION
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    gui_queue = queue.Queue()
    zhiyop = ZhiyopFace(root, gui_queue)
    logic_thread = threading.Thread(target=run_robot, args=(gui_queue,), daemon=True)
    logic_thread.start()
    root.mainloop()
