import os
import io
import json
import base64
import numpy as np
import cv2
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from insightface.app import FaceAnalysis
from face_db import (
    load_database, save_database, register_person,
    get_all_embeddings, compute_similarity
)

app = FastAPI(title="Face Recognition & Profile Web System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Buffalo_l (RetinaFace + ArcFace) with multi-core optimization
print("Initializing InsightFace Buffalo_l engine...")
import onnxruntime as ort
sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = os.cpu_count() or 8
sess_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

face_app = FaceAnalysis(
    name='buffalo_l',
    providers=['CPUExecutionProvider'],
    session_options=sess_options
)
face_app.prepare(ctx_id=0, det_size=(640, 640))
print("InsightFace Buffalo_l engine ready.")

SIMILARITY_THRESHOLD = 0.45

def decode_image_bytes(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        try:
            pil_img = Image.open(io.BytesIO(image_bytes))
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    return img

def decode_base64_image(b64_string):
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    image_bytes = base64.b64decode(b64_string)
    return decode_image_bytes(image_bytes)

@app.get("/api/profiles")
def get_profiles():
    db = load_database()
    summary = []
    for pid, data in db.items():
        summary.append({
            "id": pid,
            "name": data.get("name", "Unknown"),
            "details": data.get("details", {}),
            "face_count": len(data.get("embeddings", [])),
            "photo": data.get("photo", None)
        })
    return summary

@app.delete("/api/profiles/{person_id}")
def delete_profile(person_id: str):
    db = load_database()
    if person_id in db:
        del db[person_id]
        save_database(db)
        return {"status": "success", "message": f"ลบ {person_id} เรียบร้อยแล้ว"}
    raise HTTPException(status_code=404, detail="ไม่พบข้อมูลบุคคลนี้")

@app.post("/api/register")
async def register_api(
    person_id: str = Form(...),
    name: str = Form(...),
    history: str = Form(""),
    image: UploadFile = File(None),
    image_b64: str = Form(None)
):
    # รับรูปภาพจากไฟล์หรือ base64 จากเว็บแคม
    img = None
    if image is not None:
        content = await image.read()
        img = decode_image_bytes(content)
    elif image_b64:
        img = decode_base64_image(image_b64)

    if img is None:
        raise HTTPException(status_code=400, detail="กรุณาส่งรูปภาพใบหน้า")

    faces = face_app.get(img)
    if len(faces) == 0:
        raise HTTPException(status_code=400, detail="ไม่พบใบหน้าในรูปภาพ กรุณาลองใหม่อีกครั้ง")

    # เลือกใบหน้าที่ชัดและใหญ่ที่สุด
    faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]), reverse=True)
    emb = faces[0].embedding.tolist()

    details = {
        "Notes": history.strip()
    }

    # เก็บรูปถ่ายใบหน้าลงโฟลเดอร์ uploads เพื่อไว้เปิดดูใน Records
    safe_id = "".join([c for c in person_id if c.isalnum() or c in ('-', '_')])
    photo_rel_path = f"uploads/{safe_id}.jpg"
    photo_full_path = os.path.join(os.path.dirname(__file__), "uploads", f"{safe_id}.jpg")
    cv2.imwrite(photo_full_path, img)

    register_person(person_id.strip(), name.strip(), details, [emb], photo_path=f"/{photo_rel_path}")
    return {
        "status": "success",
        "message": f"บันทึกข้อมูล {name} สำเร็จ!",
        "person_id": person_id
    }

@app.post("/api/recognize")
async def recognize_api(
    image: UploadFile = File(None),
    image_b64: str = Form(None)
):
    img = None
    if image is not None:
        content = await image.read()
        img = decode_image_bytes(content)
    elif image_b64:
        img = decode_base64_image(image_b64)

    if img is None:
        raise HTTPException(status_code=400, detail="กรุณาส่งรูปภาพ")

    faces = face_app.get(img)
    ids, names, details_list, db_embs = get_all_embeddings()

    results = []
    img_h, img_w, _ = img.shape

    for f in faces:
        bbox = [int(v) for v in f.bbox]
        emb = f.embedding
        gender = "ชาย" if f.gender == 1 else "หญิง"
        age = int(f.age)

        matched_id = None
        matched_name = "Unknown"
        matched_details = {}
        best_sim = 0.0

        if db_embs is not None and len(db_embs) > 0:
            sims = compute_similarity(emb, db_embs)
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

            if best_sim >= SIMILARITY_THRESHOLD:
                matched_id = ids[best_idx]
                matched_name = names[best_idx]
                matched_details = details_list[best_idx]

        gender_str = "Male" if f.gender == 1 else "Female"

        results.append({
            "bbox": bbox,
            "matched": matched_name != "Unknown",
            "person_id": matched_id,
            "name": matched_name,
            "gender": gender_str,
            "details": matched_details
        })

    return {
        "face_count": len(results),
        "faces": results
    }

# Mount static and uploads folder
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

@app.get("/")
def index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="0.0.0.0", port=8000, reload=False)


@app.post("/api/preview")
async def preview_image(file: UploadFile = File(...)):
    import io
    from fastapi.responses import Response
    from PIL import Image
    data = await file.read()
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((400, 400))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return Response(content=buf.getvalue(), media_type="image/jpeg")
