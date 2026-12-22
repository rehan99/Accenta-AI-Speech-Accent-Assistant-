# Speech Accent Explorer

A Python + Flask web application based on the uploaded Speech Accent Archive notebook. It combines a rule-based speech-learning chatbot with local audio processing.

## Features
- Upload a Speech Accent Archive ZIP file from the web interface.
- Find WAV, MP3, FLAC, and OGG recordings inside the extracted dataset.
- Select a recording and process it with Librosa.
- Convert to mono, resample to 16 kHz, and normalize the audio.
- Generate waveform, spectrogram, and 13-coefficient MFCC visualizations.
- Save and play the processed WAV file.
- Attempt speech-to-text using the Google Speech Recognition service.
- Chat about accents, the archive, MFCC, spectrograms, waveforms, and speech recognition using predefined Python rules.

## Folder layout
```text
SpeechAccentChatbot/
├── app.py
├── requirements.txt
├── README.md
├── uploads/                 # uploaded ZIP is stored here
├── dataset/
│   └── Speech_Accent_Archive/  # extracted recordings go here
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── generated/           # analysis charts and processed audio
```

## Run on Windows
Open PowerShell or the VS Code terminal in this exact folder:
`C:\Users\<YOUR-WINDOWS-USERNAME>\Downloads\SpeechAccentChatbot`

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

If PowerShell blocks activation, use:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Then open Chrome:
`http://127.0.0.1:5000`
