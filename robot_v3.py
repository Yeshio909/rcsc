import os
import random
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

PIPER_MODEL_PATH = "en_GB-semaine-medium.onnx" 

CHUNK = 1280

RATE = 16000

ACKNOWLEDGEMENT_PHRASES = [
    "Please let me know if this answer is helpful la.",
    "Kindly let me know if this answers your question la.",
    "I hope this helps—please let me know if it meets your needs la.",
    "Let me know if this is clear and useful la.",
    "Please feel free to tell me if this answers your question la."
]

CLARIFICATION_PHRASES = [
    "I'm sorry, I didn't catch that. Could you please repeat your question la?",
    "Apologies, I may have missed that. Could you kindly say it again la?",
    "I’m sorry, could you repeat your question once more la?",
    "Pardon me, I didn’t quite understand. Could you please repeat that la?"
]

DETAILED_RESPONSE_PHRASES = [
    "I apologize. Let me provide a more detailed explanation la.",
    "Thank you for your patience. I will explain it in more detail la.",
    "Allow me to give you a more detailed response la.",
    "Let me clarify that further for you la."
]

FOLLOW_UP_PHRASES = [
    "May I assist you with anything else la?",
    "Do you have any other questions I can help with la?",
    "Is there anything else you would like to know la?",
    "How else may I assist you today la?"
]

GOODBYE_PHRASES = [
    "You're most welcome. Kadrinchey and goodbye la!",
    "Kadrinchey. Have a pleasant day. Goodbye la!",
    "It was my pleasure assisting you. Goodbye la!",
    "Wishing you a good day ahead. Kadrinchey and goodbye la!"
]


# 1. Initialize Models

print("🚀 Loading models... Kuzuzangpo la!")

oww_model = Model()

stt_model = WhisperModel(STT_MODEL_SIZE, device="cpu", compute_type="int8")

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_db = Chroma(persist_directory=VEC_DB_PATH, embedding_function=embeddings)

voice = PiperVoice.load(PIPER_MODEL_PATH)


# 2. Setup Mic Stream

pa = pyaudio.PyAudio()

stream = pa.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True, frames_per_buffer=CHUNK)

def flush_buffer():
    """Clears all pending audio from the microphone buffer."""
    while stream.get_read_available() > 0:
        stream.read(CHUNK, exception_on_overflow=False)

def speak(text):

    """Synthesizes and plays audio, extracting bytes from any version of AudioChunk."""

    print(f"Robot: {text}")

    stream.stop_stream() 

    output_pa = pyaudio.PyAudio()

    out_stream = output_pa.open(format=pyaudio.paInt16, channels=1, rate=voice.config.sample_rate, output=True)

    

    for result in voice.synthesize(text):

        audio_data = None

        # Try every known way to get bytes from a Piper result object

        if hasattr(result, 'audio'): audio_data = result.audio

        elif isinstance(result, bytes): audio_data = result

        else:

            for attr in dir(result):

                val = getattr(result, attr)

                if isinstance(val, (bytes, bytearray)) and not attr.startswith('_'):

                    audio_data = val

                    break

        if audio_data: out_stream.write(audio_data)

    

    out_stream.stop_stream()

    out_stream.close()

    output_pa.terminate()

    stream.start_stream() 

    while stream.get_read_available() > 0:

        stream.read(CHUNK, exception_on_overflow=False)


def listen_and_transcribe():

    """Records audio until silence and returns the transcribed text."""

    print("👂 Listening...")

    frames = []

    silent_chunks = 0

    # Record for up to 10 seconds

    for _ in range(0, int(RATE / CHUNK * 10)):

        chunk = stream.read(CHUNK, exception_on_overflow=False)

        frames.append(chunk)

        audio_np = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)

        if audio_np.size > 0:

            volume = np.sqrt(np.mean(audio_np**2))

            if volume < 300: silent_chunks += 1

            else: silent_chunks = 0

        if silent_chunks > 20: break # ~1.5s silence


    audio_data = np.frombuffer(b''.join(frames), dtype=np.int16).astype(np.float32) / 32768.0

    segments, _ = stt_model.transcribe(audio_data)

    text = " ".join([s.text for s in segments]).strip().lower()

    print(f"User: {text}")

    return text


def get_answer(question, detailed=False):

    """RAG: Search PDFs and generate response."""

    docs = vector_db.similarity_search(question, k=4 if detailed else 2)

    context = "\n".join([d.page_content for d in docs])

    

    style = "detailed and thorough" if detailed else "concise"

    prompt = f"""
    You are courteous, respectful and professional robot, reflecting values and standards expected of a civil servant of Bhutan.
    Context: {context}
    Question: {question}
    Instruction: Use ONLY the provided Context to answer factual questions by providing a {style} answer, DO NOT add any new information or make assumptions."""

    

    response = ollama.generate(model='qwen2.5:1.5b', prompt=prompt)

    return response['response']



print(f"\n✅ System Ready! Say '{WAKE_WORD}'...")

# --- MAIN INTERACTION LOGIC ---

try:

    while True:

        # 1. IDLE STATE: Wait for Wake Word

        data = stream.read(CHUNK, exception_on_overflow=False)

        audio_frame = np.frombuffer(data, dtype=np.int16)

        

        if oww_model.predict(audio_frame)[WAKE_WORD] > 0.5:

            # 2. GREETING

            speak("""Kuzuzaangpo la, I am Zhiyop, Your personal Robot Companion. You can ask me specific questions about Bhutan’s latest regulations and national goals. For example:


    'What are the new leave provisions in BCSR 2023?'


    'What are the key pillars of the 21st Century Economic Roadmap?'


How may I assist you today la?""")

            

            # Start the conversation session

            session_active = True

            current_question = listen_and_transcribe()

            

            while session_active:

                if not current_question:

                    speak(random.choice(CLARIFICATION_PHRASES))
                    current_question = listen_and_transcribe()

                    continue


                # 3. ANSWERING & VALIDATION

                satisfied = False

                while not satisfied:

                    answer = get_answer(current_question, detailed=False)

                    speak(answer)

                    speak(random.choice(ACKNOWLEDGEMENT_PHRASES))

                    

                    feedback = listen_and_transcribe()

                    if "no" in feedback:

                        speak(random.choice(DETAILED_RESPONSE_PHRASES))

                        detailed_answer = get_answer(current_question, detailed=True)

                        speak(detailed_answer)

                        # Loop will repeat "Are you satisfied?"

                    else:

                        satisfied = True


                # 5. FOLLOW-UP

                speak(random.choice(FOLLOW_UP_PHRASES))

                follow_up = listen_and_transcribe()

                

                if "no" in follow_up or "that's all" in follow_up or "thank you" in follow_up:

                    speak(random.choice(GOODBYE_PHRASES))
                    flush_buffer()
                    session_active = False # Returns to Idle State
                    oww_model.predict(audio_frame)[WAKE_WORD] = 0
                    print(f"\n✅ System Ready! Say '{WAKE_WORD}'...")

                 
                else:

                    # User asked a new question

                    current_question = follow_up

                    # Loop continues with new question


except KeyboardInterrupt:

    print("\nShutting down...")

finally:

    stream.stop_stream()

    stream.close()

    pa.terminate() 
