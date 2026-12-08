import torch
import torchaudio
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier

# 1. Load pre-trained ECAPA-TDNN model (runs on CPU or CUDA)
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb"
)

def get_embedding(audio_path: str) -> torch.Tensor:
    signal, fs = torchaudio.load(audio_path)
    # Resample to 16kHz mono if needed
    if fs != 16000:
        signal = torchaudio.transforms.Resample(fs, 16000)(signal)
    if signal.shape[0] > 1:
        signal = torch.mean(signal, dim=0, keepdim=True)
    
    with torch.no_grad():
        embedding = classifier.encode_batch(signal)
        # Squeeze to 1D tensor [192] and L2-normalize
        return F.normalize(embedding.squeeze(), p=2, dim=0)

# 2. Enrollment: Store L2-normalized embeddings per user
enrolled_users = {
    "alice": F.normalize(torch.stack([get_embedding("alice_1.wav"), get_embedding("alice_2.wav")]).mean(dim=0), p=2, dim=0),
    "bob": get_embedding("bob_1.wav"),
}

# 3. 1:N Identification
def identify_speaker(unknown_audio: str, threshold: float = 0.72):
    query_emb = get_embedding(unknown_audio)
    
    best_user = "Unknown"
    best_score = -1.0
    
    for user_id, stored_emb in enrolled_users.items():
        # Dot product of L2-normalized vectors equals cosine similarity
        score = torch.dot(query_emb, stored_emb).item()
        if score > best_score:
            best_score = score
            best_user = user_id
            
    if best_score < threshold:
        return "Unknown", best_score
    return best_user, best_score

speaker, confidence = identify_speaker("test_clip.wav")
print(f"Identified: {speaker} (Score: {confidence:.3f})")
