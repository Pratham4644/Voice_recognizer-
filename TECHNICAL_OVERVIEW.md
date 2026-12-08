# Voice Desk

Voice Desk provides dynamic speaker enrollment, single-clip identification, and
conversation transcription with diarization. The backend and UI are implemented
in Python.

## Features

- Enroll multiple speakers by name and add additional reference recordings at
  any time.
- Store normalized speaker embeddings in a local SQLite database. Original
  audio uploads are processed from temporary files and are not retained.
- Identify a speaker in an uploaded clip using cosine similarity and an
  adjustable acceptance threshold.
- Transcribe a conversation with MOSS, then map its timestamped speaker turns
  to enrolled profiles using SpeechBrain.
- Review and delete speaker profiles in the Streamlit interface.
- Use CPU or available CUDA automatically for inference.

## Models and libraries

### Speaker embeddings

SpeechBrain's `EncoderClassifier` loads
`speechbrain/spkrec-ecapa-voxceleb` (ECAPA-TDNN). Audio is decoded, converted to
mono, resampled to 16 kHz, and passed to the model. The resulting embeddings
are L2-normalized. A speaker profile stores each enrollment embedding; matching
compares the normalized query to the normalized mean of that speaker's samples
using a dot product (cosine similarity).

### Transcription and diarization

`OpenMOSS-Team/MOSS-Transcribe-Diarize` produces timestamped transcript
segments and diarization IDs. `moss-transcribe-diarize` builds model inputs and
parses the transcript; SpeechBrain then matches each sufficiently long segment
to the enrolled speaker profiles. MOSS is loaded only when transcription is
requested.

The MOSS model uses `trust_remote_code=True`; this permits code from the model
repository to execute while loading the model. Review the upstream model code
and license before deploying it.

### Runtime packages

`requirements.txt` records the runtime dependencies. The main libraries are:

- PyTorch: tensors and model inference.
- Torchaudio and TorchCodec: audio decoding and resampling.
- SpeechBrain: speaker embeddings.
- Transformers and `moss-transcribe-diarize`: MOSS model inference and parsing.
- Streamlit: Python-based web interface.

## Application files

- `app.py`: Streamlit UI for enrollment, identification, transcription, and
  profile management.
- `voice_backend.py`: audio validation, speaker model loading, SQLite storage,
  enrollment, and identification.
- `moss_backend.py`: lazy MOSS loading, transcript parsing, and speaker mapping.
- `main.py`: command-line enrollment, identification, listing, and deletion.
- `moss_speechbrain.py`: command-line conversation transcription.

## Data and privacy

The default SQLite database is `data/speakers.sqlite3`; it contains speaker
names and voice embeddings. Embeddings are biometric data, so protect this
database and restrict access to the machine. The database and its SQLite
sidecar files are excluded by `.gitignore`. Raw UI uploads are removed after
processing. Model files are downloaded into `pretrained_models/` and are also
excluded from Git.

The application accepts WAV, FLAC, MP3, M4A, and OGG uploads up to 100 MB total
per operation. Audio must be decodable and at least 0.4 seconds long; audio
longer than 30 minutes is rejected. Speaker recordings should be clean and
representative. Similarity thresholds are configurable in the UI and should
be calibrated with validation recordings for the intended environment.

This configuration is intended for a trusted local machine. The Streamlit UI
does not provide user authentication or encrypt the local database. Before
exposing it to other users or networks, add authentication, HTTPS, and suitable
access controls and data-retention policies.

## Setup on Windows

Use Python 3.11 and run these commands from the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The MOSS helper dependency is pinned to an upstream Git commit in
`requirements.txt`. Installing that dependency requires Git and internet
access. The first inference run also downloads pretrained model files.

Start the UI:

```powershell
streamlit run app.py
```

## Command-line usage

Enroll a speaker and optionally add more recordings to the same profile:

```powershell
python main.py enroll Alice alice_1.wav alice_2.wav
python main.py enroll Bob bob_1.wav
```

Identify a clip, list profiles, or delete one:

```powershell
python main.py identify test_clip.wav --threshold 0.72
python main.py speakers
python main.py delete Alice
```

Transcribe and identify speakers in a conversation:

```powershell
python moss_speechbrain.py conversation.wav --threshold 0.55
```

Run backend tests:

```powershell
python -m unittest discover -s tests -v
```
