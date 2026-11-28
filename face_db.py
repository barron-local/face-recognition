import json
import os
import numpy as np

DB_FILE = os.path.join(os.path.dirname(__file__), "database", "profiles.json")

def load_database():
    if not os.path.exists(DB_FILE):
        return {}
    with open(DB_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def save_database(data):
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def register_person(person_id, name, details, embeddings, photo_path=None):
    """
    embeddings: list of 512-dim lists (floats)
    details: dict containing any custom fields e.g. age, position, notes, history
    photo_path: relative path to saved image e.g. "uploads/EMP-01.jpg"
    """
    db = load_database()
    current = db.get(person_id, {})
    db[person_id] = {
        "name": name,
        "details": details,
        "embeddings": embeddings,
        "photo": photo_path or current.get("photo", None)
    }
    save_database(db)

def get_all_embeddings():
    db = load_database()
    ids = []
    names = []
    details_list = []
    embs = []
    for pid, info in db.items():
        for emb in info.get("embeddings", []):
            ids.append(pid)
            names.append(info.get("name", "Unknown"))
            details_list.append(info.get("details", {}))
            embs.append(emb)
    
    if len(embs) == 0:
        return ids, names, details_list, None
    return ids, names, details_list, np.array(embs, dtype=np.float32)

def compute_similarity(emb1, emb2_matrix):
    """
    Cosine similarity between vector (512,) and matrix (N, 512)
    embeddings from ArcFace are usually already normalized, but we ensure here.
    """
    norm1 = np.linalg.norm(emb1)
    if norm1 > 0:
        emb1 = emb1 / norm1
    norms = np.linalg.norm(emb2_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-6
    emb2_normed = emb2_matrix / norms
    sims = np.dot(emb2_normed, emb1)
    return sims
