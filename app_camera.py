import cv2
import numpy as np
import time
from insightface.app import FaceAnalysis
from face_db import get_all_embeddings, compute_similarity
from ui_helper import draw_person_card

# เกณฑ์ความเหมือน (Threshold สำหรับ ArcFace แนะนำ 0.45 - 0.55)
SIMILARITY_THRESHOLD = 0.45

def main():
    print("==================================================")
    print("      ระบบสแกนใบหน้าและแสดงประวัติบุคคล (ArcFace)   ")
    print("==================================================")
    print("กำลังโหลดโมเดล InsightFace (RetinaFace + ArcFace)...")
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("โหลดโมเดลเสร็จสิ้น!")

    # โหลดฐานข้อมูล
    ids, names, details_list, db_embs = get_all_embeddings()
    print(f"พบข้อมูลบุคคลในระบบ: {len(set(ids))} คน ({len(ids)} ใบหน้า)")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: ไม่พบกล้องเว็บแคม หรือไม่สามารถเปิดกล้องได้")
        return

    # ปรับขนาดภาพเพื่อความลื่นไหล
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fps_time = time.time()
    fps_count = 0
    fps_display = 0

    print("เปิดกล้องเรียบร้อย - กด 'q' เพื่อออกจากโปรแกรม")
    print("กด 'r' เพื่อรีเฟรชฐานข้อมูลประวัติ")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ไม่สามารถรับสัญญาณภาพจากกล้องได้")
            break

        # คำนวณ FPS
        fps_count += 1
        if time.time() - fps_time >= 1.0:
            fps_display = fps_count
            fps_count = 0
            fps_time = time.time()

        # ตรวจจับใบหน้าและดึง feature embedding
        faces = app.get(frame)

        for face in faces:
            bbox = face.bbox
            emb = face.embedding

            matched_name = "Unknown"
            matched_details = {}
            best_sim = 0.0

            if db_embs is not None and len(db_embs) > 0:
                sims = compute_similarity(emb, db_embs)
                best_idx = np.argmax(sims)
                best_sim = float(sims[best_idx])

                if best_sim >= SIMILARITY_THRESHOLD:
                    matched_name = names[best_idx]
                    matched_details = details_list[best_idx]

            # วาดกรอบและแสดงการ์ดประวัติ
            frame = draw_person_card(frame, bbox, matched_name, matched_details, best_sim if matched_name != "Unknown" else None)

        # แสดงแถบสถานะด้านบน
        cv2.rectangle(frame, (10, 10), (330, 45), (30, 30, 30), -1)
        cv2.putText(frame, f"FPS: {fps_display} | Faces: {len(faces)} | [Q] Quit", (18, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)

        cv2.imshow("Face Recognition & Profile System - InsightFace SOTA", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            ids, names, details_list, db_embs = get_all_embeddings()
            print(f"รีเฟรชฐานข้อมูลแล้ว: {len(set(ids))} คน")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
