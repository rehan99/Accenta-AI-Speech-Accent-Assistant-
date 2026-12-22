import os
import re
import random
import zipfile
import datetime
from pathlib import Path

import numpy as np
import librosa
import librosa.display
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import speech_recognition as sr

from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
DATASET_DIR = BASE_DIR / "dataset" / "Speech_Accent_Archive"
OUTPUT_DIR = BASE_DIR / "static" / "generated"
ALLOWED_AUDIO = {".wav", ".mp3", ".flac", ".ogg"}
ALLOWED_ARCHIVE = {".zip"}
TARGET_SAMPLE_RATE = 16000

for folder in (UPLOAD_DIR, DATASET_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

dataset_audio_files = []
selected_audio = None
analysis_info = {}
dataset_text = ""

DATASET_DESCRIPTION = """Everyone who speaks a language speaks it with an accent.
A particular accent reflects a person's linguistic background.
The Speech Accent Archive contains recordings of native and non-native speakers of English
reading the same English paragraph. It is used as a teaching and research tool to compare
accents and investigate linguistic variables. Accents are systematic speech patterns, not
simply mistaken speech."""

def refresh_audio_files():
    global dataset_audio_files
    dataset_audio_files = sorted(
        str(path) for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in ALLOWED_AUDIO
    )
    return dataset_audio_files

def extract_dataset(zip_path):
    """Extract a ZIP safely, preventing path traversal."""
    root = DATASET_DIR.resolve()
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            destination = (DATASET_DIR / member.filename).resolve()
            if destination != root and root not in destination.parents:
                raise ValueError("Unsafe ZIP file path detected.")
        archive.extractall(DATASET_DIR)
    return refresh_audio_files()

def process_recording(audio_path):
    global analysis_info, dataset_text
    original_audio, original_rate = librosa.load(audio_path, sr=None, mono=False)
    audio, sample_rate = librosa.load(audio_path, sr=None, mono=True)
    duration = len(audio) / sample_rate
    maximum = float(np.max(audio)) if len(audio) else 0.0
    minimum = float(np.min(audio)) if len(audio) else 0.0
    average = float(np.mean(audio)) if len(audio) else 0.0
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0

    mono_audio = audio
    resampled = librosa.resample(mono_audio, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE) if sample_rate != TARGET_SAMPLE_RATE else mono_audio
    if np.max(np.abs(resampled)) > 0:
        normalized = librosa.util.normalize(resampled)
    else:
        normalized = resampled.copy()

    processed_path = OUTPUT_DIR / "processed_speech.wav"
    sf.write(processed_path, normalized, TARGET_SAMPLE_RATE, subtype="PCM_16")

    # Waveform
    waveform_path = OUTPUT_DIR / "waveform.png"
    plt.figure(figsize=(10, 3))
    librosa.display.waveshow(normalized, sr=TARGET_SAMPLE_RATE)
    plt.title("Speech waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(waveform_path, dpi=140)
    plt.close()

    # Spectrogram
    stft_result = librosa.stft(normalized)
    magnitude = np.abs(stft_result)
    spectrogram_db = librosa.amplitude_to_db(magnitude, ref=np.max)
    spectrogram_path = OUTPUT_DIR / "spectrogram.png"
    plt.figure(figsize=(10, 3.5))
    librosa.display.specshow(spectrogram_db, sr=TARGET_SAMPLE_RATE, x_axis="time", y_axis="hz")
    plt.colorbar(format="%+2.0f dB")
    plt.title("Speech spectrogram")
    plt.tight_layout()
    plt.savefig(spectrogram_path, dpi=140)
    plt.close()

    # MFCC
    mfcc_features = librosa.feature.mfcc(y=normalized, sr=TARGET_SAMPLE_RATE, n_mfcc=13)
    mfcc_path = OUTPUT_DIR / "mfcc.png"
    plt.figure(figsize=(10, 3.5))
    librosa.display.specshow(mfcc_features, sr=TARGET_SAMPLE_RATE, x_axis="time")
    plt.colorbar()
    plt.title("MFCC features (13 coefficients)")
    plt.ylabel("MFCC coefficient")
    plt.tight_layout()
    plt.savefig(mfcc_path, dpi=140)
    plt.close()

    analysis_info = {
        "filename": Path(audio_path).name,
        "original_sample_rate": int(sample_rate),
        "target_sample_rate": TARGET_SAMPLE_RATE,
        "samples": int(len(audio)),
        "duration": round(duration, 2),
        "maximum_amplitude": round(maximum, 4),
        "minimum_amplitude": round(minimum, 4),
        "average_amplitude": round(average, 4),
        "peak_amplitude": round(peak, 4),
        "mfcc_shape": f"{mfcc_features.shape[0]} × {mfcc_features.shape[1]}",
        "processed_audio": "/generated/processed_speech.wav",
        "waveform": "/generated/waveform.png",
        "spectrogram": "/generated/spectrogram.png",
        "mfcc": "/generated/mfcc.png",
    }
    dataset_text = speech_to_text(str(processed_path))
    analysis_info["recognized_text"] = dataset_text or "Speech could not be recognized. You can still explore the audio analysis."
    return analysis_info

def speech_to_text(audio_path):
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            recording = recognizer.record(source)
        return recognizer.recognize_google(recording, language="en-US")
    except sr.UnknownValueError:
        return ""
    except sr.RequestError:
        return ""

def chatbot_response(user_input):
    message = user_input.lower().strip()
    if not message:
        return "Please type a question so I can help."
    if re.search(r"\b(hello|hi|hey)\b", message):
        return "Hello! Welcome to the Speech Accent Explorer. Ask me about accents, speech analysis, MFCC, or the dataset."
    elif "how are you" in message:
        return "I'm doing well, thanks! Ready to explore speech and accents with you."
    elif "your name" in message:
        return "I'm the Speech Accent Explorer, a Python-powered rule-based chatbot."
    elif "accent" in message:
        return ("An accent reflects a person's linguistic background and influences pronunciation. "
                "The Speech Accent Archive helps researchers compare speech patterns across speakers.")
    elif "speech accent archive" in message or "archive" in message:
        return ("The Speech Accent Archive from George Mason University contains recordings of "
                "native and non-native English speakers reading the same paragraph. It supports "
                "teaching and linguistic research.")
    elif "linguistic background" in message:
        return "Linguistic background refers to the languages and language experiences that influence how a person speaks."
    elif "dataset" in message or "recording" in message:
        return f"The Speech Accent Archive is the dataset used here. I currently found {len(refresh_audio_files())} audio recording(s) in the dataset folder."
    elif "mfcc" in message:
        return "MFCC means Mel-Frequency Cepstral Coefficients. These features summarize useful characteristics of the speech signal and are commonly used in speech processing."
    elif "spectrogram" in message:
        return "A spectrogram visualizes how the frequency content of a speech signal changes over time."
    elif "waveform" in message:
        return "A waveform plots the audio signal's amplitude over time. It helps visualize pauses, loudness changes, and the overall shape of speech."
    elif "speech recognition" in message or "speech to text" in message:
        return "Speech recognition converts spoken language into written text. This app uses Google's online recognition service, so an internet connection is needed for transcription."
    elif "artificial intelligence" in message or message == "ai":
        return "Artificial intelligence is the broad field of building systems that perform tasks commonly associated with human intelligence."
    elif "machine learning" in message:
        return "Machine learning is a branch of AI where systems learn patterns from data rather than relying only on explicitly written rules."
    elif "time" in message:
        return "The current time is " + datetime.datetime.now().strftime("%I:%M %p") + "."
    elif "date" in message:
        return "Today's date is " + datetime.date.today().strftime("%d %B %Y") + "."
    elif "joke" in message:
        return random.choice([
            "Why do programmers prefer dark mode? Because light attracts bugs!",
            "Why was the computer cold? It left its Windows open!",
            "What is a computer's favorite snack? Microchips!"
        ])
    elif "thank" in message:
        return "You're welcome! Keep exploring."
    elif message in {"help", "commands", "what can you do"}:
        return ("Try asking: What is an accent? What is the Speech Accent Archive? "
                "What is MFCC? Explain spectrogram. What is a waveform? "
                "What is speech recognition? What is machine learning? Tell me a joke.")
    elif message in {"bye", "exit", "quit"}:
        return "Goodbye! Thanks for using Speech Accent Explorer."
    return "I don't have a predefined answer for that yet. Type 'help' to see topics I understand."

def render_home(upload_message="", analysis_message="", chat_user="", chat_response=""):
    refresh_audio_files()
    return render_template(
        "index.html",
        recording_count=len(dataset_audio_files),
        recordings=[Path(p).name for p in dataset_audio_files[:100]],
        selected=Path(selected_audio).name if selected_audio else None,
        analysis=analysis_info,
        dataset_description=DATASET_DESCRIPTION,
        upload_message=upload_message,
        analysis_message=analysis_message,
        chat_user=chat_user,
        chat_response=chat_response
    )

@app.route("/")
def home():
    return render_home()

@app.route("/upload", methods=["POST"])
def upload_dataset():
    file = request.files.get("dataset")
    if not file or not file.filename:
        return render_home(upload_message="Choose the Speech Accent Archive ZIP file first.")
    if Path(file.filename).suffix.lower() not in ALLOWED_ARCHIVE:
        return render_home(upload_message="Please upload a .zip dataset file.")
    filename = secure_filename(file.filename)
    zip_path = UPLOAD_DIR / filename
    file.save(zip_path)
    try:
        found = extract_dataset(zip_path)
        if not found:
            return render_home(upload_message="The ZIP was extracted, but no WAV, MP3, FLAC, or OGG recordings were found.")
        return render_home(upload_message=f"Dataset loaded successfully. Found {len(found)} audio recording(s).")
    except Exception as error:
        return render_home(upload_message=f"Could not extract dataset: {error}")

@app.route("/select", methods=["POST"])
def select_recording():
    global selected_audio, analysis_info
    try:
        index = int(request.form.get("index", -1))
        files = refresh_audio_files()
        if index < 0 or index >= min(len(files), 100):
            return render_home(analysis_message="Please select a valid recording.")
        selected_audio = files[index]
        analysis_info = process_recording(selected_audio)
        return render_home(analysis_message="Recording analyzed successfully.")
    except Exception as error:
        return render_home(analysis_message=f"Audio processing failed: {error}")

@app.route("/chat", methods=["POST"])
def chat():
    message = request.form.get("message", "").strip()
    if not message:
        return render_home()
    return render_home(chat_user=message, chat_response=chatbot_response(message))

@app.route("/generated/<path:filename>")
def generated_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)

@app.route("/audio/<int:index>")
def audio_file(index):
    files = refresh_audio_files()
    if index < 0 or index >= len(files):
        return "Recording not found", 404
    return send_from_directory(Path(files[index]).parent, Path(files[index]).name)

if __name__ == "__main__":
    refresh_audio_files()
    app.run(debug=True, host="127.0.0.1", port=5000)
