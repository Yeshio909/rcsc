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
# PHRASES (NO FILLERS)
# =========================
ACKNOWLEDGEMENT_PHRASES = [
    "Could you kindly confirm if this response was helpful, yes or no la?",
    "Would you say this addresses your inquiry effectively, yes or no la?",
    "May I know if this information meets your requirements, yes or no la?",
    "Is the provided solution satisfactory for your needs, yes or no la?"
]

CLARIFICATION_PHRASES = [
    "i'm sorry, i didn't catch that. could you repeat your question la?",
    "apologies, could you please say that again la?",
    "i did not understand clearly. please repeat la?"
]

DETAILED_RESPONSE_PHRASES = [
    "i will explain it in more detail la.",
    "allow me to clarify further la.",
    "let me give a more detailed explanation la."
]

FOLLOW_UP_PHRASES = [
    "may i assist you with anything else la?",
    "do you have any other questions la?",
    "is there anything else you need la?"
]

GOODBYE_PHRASES = [
    "you're most welcome. kadrinchey and goodbye la!",
    "thank you. goodbye la!",
    "it was my pleasure assisting you. kadrinchey la!"
]


# =========================
# INIT MODELS
# =========================
print("🚀 Loading models... Kuzuzangpo la!")

oww_model = Model()
stt_model = WhisperModel(STT_MODEL_SIZE, device="cpu", compute_type="int8")

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_db = Chroma(persist_directory=VEC_DB_PATH, embedding_function=embeddings)

voice = PiperVoice.load(PIPER_MODEL_PATH)


# =========================
# AUDIO SETUP
# =========================
pa = pyaudio.PyAudio()
stream = pa.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=RATE,
    input=True,
    frames_per_buffer=CHUNK
)


def flush_buffer():
    while stream.get_read_available() > 0:
        stream.read(CHUNK, exception_on_overflow=False)


def speak(text):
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

        if hasattr(result, "audio"):
            audio_data = result.audio
        elif isinstance(result, (bytes, bytearray)):
            audio_data = result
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


def speak_human(phrases):
    speak(random.choice(phrases))


# =========================
# LISTEN / STT
# =========================
def listen_and_transcribe():
    print("👂 Listening...")

    frames = []
    silent_chunks = 0

    for _ in range(int(RATE / CHUNK * 10)):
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

    audio_data = (
        np.frombuffer(b"".join(frames), dtype=np.int16)
        .astype(np.float32) / 32768.0
    )

    segments, _ = stt_model.transcribe(audio_data)
    text = " ".join([s.text for s in segments]).strip().lower()

    print(f"User: {text}")
    return text


# =========================
# QUESTION REFINEMENT
# =========================
def refine_question(raw_text):
    prompt = f"""
You are a speech-to-text correction system.

TASK:
- Fix grammar and misheard words
- Keep EXACT meaning

RULES:
- Output ONLY corrected sentence
- NO explanations
- NO extra text

Input: {raw_text}

Output:
"""

    response = ollama.generate(model="qwen2.5:1.5b", prompt=prompt)

    cleaned = response["response"].strip().lower()
    cleaned = cleaned.replace("\n", " ").replace('"', "").strip()

    print(f"Refined Question: {cleaned}")
    return cleaned


# =========================
# RAG ANSWER
# =========================
def get_answer(question, detailed=False):

    docs = vector_db.similarity_search(question, k=7 if detailed else 4)

    if not docs:
        return "i could not find this information in the provided documents la."

    context = "\n".join([d.page_content for d in docs])

    style_rule = (
        "You MUST give a SHORT answer.\n- 2 to 3 sentences maximum\n"
        if not detailed else
        "You MUST give a DETAILED explanation.\n- Step by step if needed\n"
    )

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

{style_rule}

Context:
{context}

Question:
{question}

Answer:
"""

    response = ollama.generate(model="qwen2.5:1.5b", prompt=prompt)
    return response["response"].strip()


# =========================
# MAIN LOOP
# =========================
print(f"\n✅ System Ready! Say '{WAKE_WORD}'...")

last_question = ""
listening_for_wakeword = True   # ✅ ADDED FLAG

try:
    while True:

        if listening_for_wakeword:   # ✅ ONLY LISTEN FOR WAKE WORD HERE
            data = stream.read(CHUNK, exception_on_overflow=False)
            audio_frame = np.frombuffer(data, dtype=np.int16)
            state = oww_model.predict(audio_frame)[WAKE_WORD]

            print(state)

            if state > 0.5:
                listening_for_wakeword = False   # 🔒 disable wake word during session

                speak("kuzuzaangpo la, i am zhiyop. Your personal robot assistant. How may i assist you today la?")

                session_active = True

                raw = listen_and_transcribe()
                current_question = refine_question(raw)

                while session_active:

                    if not current_question or len(current_question.split()) < 3:
                        speak_human(CLARIFICATION_PHRASES)
                        raw = listen_and_transcribe()
                        current_question = refine_question(raw)
                        continue

                    if current_question == last_question:
                        speak("it seems like the same question la.")

                    last_question = current_question
                    satisfied = False

                    while not satisfied:

                        answer = get_answer(current_question, detailed=False)
                        speak(answer)

                        speak_human(ACKNOWLEDGEMENT_PHRASES)
                        feedback = listen_and_transcribe()

                        negative = ["no", "not really", "unclear", "don't understand", "nope"]

                        if any(x in feedback for x in negative):

                            speak_human(DETAILED_RESPONSE_PHRASES)

                            detailed_answer = get_answer(current_question, detailed=True)
                            speak(detailed_answer)

                            speak_human(ACKNOWLEDGEMENT_PHRASES)
                            feedback = listen_and_transcribe()

                        else:
                            satisfied = True

                    speak_human(FOLLOW_UP_PHRASES)
                    follow = listen_and_transcribe()

                    if any(x in follow for x in ["no", "that's all", "thank you"]):
                        speak_human(GOODBYE_PHRASES)
                        session_active = False

                        flush_buffer()

                        listening_for_wakeword = True   # 🔓 RE-ENABLE WAKE WORD
                        print(f"\n✅ System Ready! Say '{WAKE_WORD}'...")

                    else:
                        raw = follow
                        current_question = refine_question(raw)

except KeyboardInterrupt:
    print("\nShutting down...")

finally:
    stream.stop_stream()
    stream.close()
    pa.terminate()
