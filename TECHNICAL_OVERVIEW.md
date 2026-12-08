# Voice Identification and Diarization

This project contains two Python scripts for identifying speakers in audio:

- `main.py` identifies one speaker in a test clip by comparing it with enrolled voices.
- `moss_speechbrain.py` transcribes and diarizes a conversation, then maps diarization speaker labels to enrolled people.

## Models

### SpeechBrain ECAPA-TDNN

Both scripts load `speechbrain/spkrec-ecapa-voxceleb` with SpeechBrain's
`EncoderClassifier`. It converts an audio segment into a speaker embedding, a
numeric representation used to compare voices. The script L2-normalizes each
embedding so the dot product between two embeddings is their cosine similarity.

The model is downloaded and cached under
`pretrained_models/spkrec-ecapa-voxceleb` the first time it is loaded.

### OpenMOSS Transcribe-Diarize

`moss_speechbrain.py` also loads `OpenMOSS-Team/MOSS-Transcribe-Diarize`
through Hugging Face Transformers. MOSS produces a transcript with timestamps
and diarization labels (for example, `[S01]`). The script parses those segments
and uses SpeechBrain to map each diarization label to an enrolled speaker.

The MOSS model is loaded with `trust_remote_code=True`, which permits model
repository code to run as part of loading the model.

## Processing flow

### `main.py`

1. Load the enrolled audio files and `test_clip.wav`.
2. Decode audio with Torchaudio, resample it to 16 kHz if necessary, and
   convert multi-channel audio to mono.
3. Generate normalized SpeechBrain speaker embeddings.
4. Average Alice's two enrollment embeddings and normalize the result; use
   Bob's single enrollment embedding.
5. Compare the test embedding to each enrolled embedding using cosine
   similarity. Return the best match only if its score is at least `0.72`;
   otherwise return `Unknown`.

This script performs speaker identification only; it does not transcribe audio.

### `moss_speechbrain.py`

1. Load the conversation audio and prepare a MOSS transcription request using
   the `moss_transcribe_diarize` helper package.
2. Generate and parse timestamped transcript segments with MOSS.
3. For each diarization speaker label, extract the corresponding audio segment
   and identify its speaker with SpeechBrain.
4. Print the transcript with the matched names.

Audio segments shorter than 6,400 samples (0.4 seconds at 16 kHz) are labeled
`Unknown`. The speaker-match threshold is `0.55`.

In the current enrollment mapping, `alice_1.wav` and `alice_2.wav` are labeled
`ps`, and `bob_1.wav` is labeled `saransh`. Change the labels in
`moss_speechbrain.py` if you want different display names.

## Audio files

Run the scripts from the project directory so their relative audio paths
resolve. The expected files are:

| File | Purpose |
| --- | --- |
| `alice_1.wav` | First Alice enrollment recording |
| `alice_2.wav` | Second Alice enrollment recording |
| `bob_1.wav` | Bob enrollment recording |
| `test_clip.wav` | Single-speaker test input for `main.py` and conversation input for `moss_speechbrain.py` |

These must contain real, decodable audio. An empty file renamed to `.wav` is
not a valid recording. The scripts resample audio to 16 kHz and convert it to
mono when loading it.

## Libraries and environment

The project uses the `.venv` virtual environment with Python 3.11.9. The
following packages were present in that environment when this document was
written:

| Library | Version | Role |
| --- | --- | --- |
| PyTorch (`torch`) | 2.15.0 | Tensor operations and model inference |
| Torchaudio (`torchaudio`) | 2.11.1 | Audio loading and resampling |
| TorchCodec (`torchcodec`) | 1.0.0 | Audio decoding backend used by Torchaudio |
| SpeechBrain (`speechbrain`) | 1.1.2 | ECAPA-TDNN speaker embeddings |
| Transformers (`transformers`) | 5.27.0 | Loading and running the MOSS model |
| `moss-transcribe-diarize` | — | MOSS transcription helpers and transcript parser |

To activate the environment in PowerShell:

```powershell
Set-Location E:\VOICE
.\.venv\Scripts\Activate.ps1
```

Run either script with the environment's Python:

```powershell
python .\main.py
python .\moss_speechbrain.py
```

The first run may download model files and needs internet access. On Windows,
SpeechBrain may print a warning about symlinks while caching model files; this
warning does not by itself indicate that inference failed.
