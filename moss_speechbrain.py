# import re
# import torch
# import torchaudio
# import torch.nn.functional as F
# from speechbrain.inference.speaker import EncoderClassifier
# from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

# # 1. Load your existing SpeechBrain Voice Recognizer
# speaker_model = EncoderClassifier.from_hparams(
#     source="speechbrain/spkrec-ecapa-voxceleb",
#     savedir="pretrained_models/spkrec-ecapa-voxceleb"
# )

# # 2. Load OpenMOSS-Team/MOSS-Transcribe-Diarize (requires trust_remote_code=True)
# MODEL_ID = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
# device = "cuda" if torch.cuda.is_available() else "cpu"
# dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
# moss_model = AutoModelForSpeechSeq2Seq.from_pretrained(
#     MODEL_ID,
#     trust_remote_code=True,
#     torch_dtype=dtype
# ).to(device)

# def load_audio_16k(audio_path: str) -> torch.Tensor:
#     signal, fs = torchaudio.load(audio_path)
#     if fs != 16000:
#         signal = torchaudio.transforms.Resample(fs, 16000)(signal)
#     if signal.shape[0] > 1:
#         signal = torch.mean(signal, dim=0, keepdim=True)
#     return signal

# def get_embedding(signal_chunk: torch.Tensor) -> torch.Tensor:
#     with torch.no_grad():
#         emb = speaker_model.encode_batch(signal_chunk)
#         return F.normalize(emb.squeeze(), p=2, dim=0)

# # 3. Enroll your team voices
# enrolled_users = {
#     "ps": get_embedding(load_audio_16k("alice_1.wav")),  # Replace with actual audio files for each user
#     "saransh": get_embedding(load_audio_16k("bob_1.wav")),
    
# }

# def identify_speaker(signal_chunk: torch.Tensor, threshold: float = 0.55) -> str:
#     # Skip clips shorter than 0.4s (6400 samples at 16kHz)
#     if signal_chunk.shape[1] < 6400:
#         return "Unknown"
#     query_emb = get_embedding(signal_chunk)
#     best_user, best_score = "Unknown", -1.0
#     for user_id, stored_emb in enrolled_users.items():
#         score = torch.dot(query_emb, stored_emb).item()
#         if score > best_score:
#             best_score = score
#             best_user = user_id
#     return best_user if best_score >= threshold else "Unknown"

# def transcribe_and_identify(conversation_wav: str):
#     full_signal = load_audio_16k(conversation_wav)
#     audio_np = full_signal.squeeze().numpy()

#     # Prompt with hotwords so Indian names are spelled accurately
#     prompt = (
#         "Please transcribe the audio into text. Each segment must start with the start "
#         "timestamp and speaker ID ([S01], [S02], [S03]...), followed by the spoken content, "
#         "and end with the end timestamp. Hotwords: Saransh, PS, Dhrual, Shuvendu"
#     )

#     inputs = processor(
#         text=prompt,
#         audio=[audio_np],
#         sampling_rate=16000,
#         return_tensors="pt"
#     ).to(device)

#     with torch.no_grad():
#         generated_ids = moss_model.generate(**inputs, max_new_tokens=2048)

#     raw_output = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
#     print("--- RAW MOSS OUTPUT ---")
#     print(raw_output)

#     # Parse MOSS canonical format: [start_time][Sxx]transcribed speech[end_time]
#     pattern = r"\[(\d+\.\d+)\]\[(S\d+)\](.*?)\[(\d+\.\d+)\]"
#     matches = re.findall(pattern, raw_output, flags=re.DOTALL)

#     speaker_map = {}
#     final_lines = []

#     for start_str, spk_tag, text, end_str in matches:
#         start_sample = int(float(start_str) * 16000)
#         end_sample = int(float(end_str) * 16000)
#         clean_text = text.strip()

#         # Match [S01], [S02] to real names via SpeechBrain
#         if spk_tag not in speaker_map or speaker_map[spk_tag] == "Unknown":
#             audio_slice = full_signal[:, start_sample:end_sample]
#             speaker_map[spk_tag] = identify_speaker(audio_slice)

#         real_name = speaker_map[spk_tag]
#         final_lines.append(f'{real_name} said "{clean_text}"')

#     print("\n--- FINAL SPEECHBRAIN + MOSS TRANSCRIPT ---")
#     print("\n".join(final_lines))

# # Run on your group conversation
# transcribe_and_identify("group_conversation.wav")

import torch
import torchaudio
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier
from transformers import AutoModelForCausalLM, AutoProcessor
from moss_transcribe_diarize import parse_transcript
from moss_transcribe_diarize.inference_utils import (
    build_transcription_messages,
    generate_transcription,
    resolve_device,
)

# 1. Load your existing SpeechBrain Voice Recognizer
speaker_model = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb"
)

# 2. Load OpenMOSS-Team/MOSS-Transcribe-Diarize using official helpers
MODEL_ID = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
device = resolve_device("auto")
dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

moss_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    dtype="auto",
    attn_implementation="sdpa",
).to(dtype=dtype).to(device).eval()

processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

def load_audio_16k(audio_path: str) -> torch.Tensor:
    signal, fs = torchaudio.load(audio_path)
    if fs != 16000:
        signal = torchaudio.transforms.Resample(fs, 16000)(signal)
    if signal.shape[0] > 1:
        signal = torch.mean(signal, dim=0, keepdim=True)
    return signal

def get_embedding(signal_chunk: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        emb = speaker_model.encode_batch(signal_chunk)
        return F.normalize(emb.squeeze(), p=2, dim=0)

# 3. Enroll your team voices using the files currently in E:\VOICE
enrolled_users = {
    "ps": F.normalize(
        torch.stack([
            get_embedding(load_audio_16k("alice_1.wav")),
            get_embedding(load_audio_16k("alice_2.wav"))
        ]).mean(dim=0),
        p=2,
        dim=0
    ),
    "saransh": get_embedding(load_audio_16k("bob_1.wav")),
}

def identify_speaker(signal_chunk: torch.Tensor, threshold: float = 0.55) -> str:
    if signal_chunk.shape[1] < 6400:
        return "Unknown"
    query_emb = get_embedding(signal_chunk)
    best_user, best_score = "Unknown", -1.0
    for user_id, stored_emb in enrolled_users.items():
        score = torch.dot(query_emb, stored_emb).item()
        if score > best_score:
            best_score = score
            best_user = user_id
    return best_user if best_score >= threshold else "Unknown"

def transcribe_and_identify(conversation_wav: str):
    full_signal = load_audio_16k(conversation_wav)

    messages = build_transcription_messages(conversation_wav)
    result = generate_transcription(
        moss_model,
        processor,
        messages,
        max_new_tokens=2048,
        do_sample=False,
        device=device,
        dtype=dtype,
    )

    print("--- RAW MOSS OUTPUT ---")
    print(result["text"])

    speaker_map = {}
    final_lines = []

    for seg in parse_transcript(result["text"]):
        spk_tag = seg.speaker
        if spk_tag not in speaker_map or speaker_map[spk_tag] == "Unknown":
            start_sample = int(seg.start * 16000)
            end_sample = int(seg.end * 16000)
            audio_slice = full_signal[:, start_sample:end_sample]
            speaker_map[spk_tag] = identify_speaker(audio_slice)

        real_name = speaker_map[spk_tag]
        final_lines.append(f'{real_name} said "{seg.text.strip()}"')

    print("\n--- FINAL SPEECHBRAIN + MOSS TRANSCRIPT ---")
    print("\n".join(final_lines))

# Run on test_clip.wav
transcribe_and_identify("test_clip.wav")
