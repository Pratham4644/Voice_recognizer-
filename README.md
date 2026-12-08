# Voice Desk

Voice Desk is a local Python application for speaker enrollment, speaker
identification, and conversation transcription with diarization.

## Features

- Enroll multiple speakers and add more voice samples through the UI or CLI.
- Persist speaker embeddings in a local SQLite database.
- Identify a speaker in an uploaded clip with a configurable similarity
  threshold.
- Transcribe conversations with MOSS and map diarization turns to enrolled
  speakers with SpeechBrain.
- Manage and delete stored speaker profiles.

## Quick start (Windows)

Use Python 3.11 from the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

The MOSS helper dependency is pinned to an upstream Git commit, so setup
requires Git and internet access. Pretrained model files are downloaded the
first time each model is used.

## Command line

```powershell
python main.py enroll Alice alice_1.wav alice_2.wav
python main.py identify test_clip.wav
python main.py speakers
python moss_speechbrain.py conversation.wav
```

Run the backend tests with:

```powershell
python -m unittest discover -s tests -v
```

## Data and deployment

Speaker embeddings are biometric data stored in `data/speakers.sqlite3`.
Uploaded audio is temporary and is not retained by the UI. Do not commit the
database, local audio recordings, or downloaded model files. The app is
intended for trusted local use; it does not include authentication or database
encryption. Review the MOSS model code before allowing its `trust_remote_code`
implementation to run.

See [TECHNICAL_OVERVIEW.md](TECHNICAL_OVERVIEW.md) for backend details,
dependencies, thresholds, supported audio formats, and additional run
instructions.
