import os
import sys
import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from face_db import register_person, load_database

def init_insightface():
    print("กำลังโหลดโมเดล SOTA: InsightFace Buffalo_l...")
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("โหลดโมเดลเสร็จสิ้น!")
    return app

def register_from_image(image_path, person_id, name, details, app=None):
    if app is None:
        app = init_insightface()

    if not os.path.exists(image_path):
        print(f"Error: ไม่พบไฟล์ภาพ {image_path}")
        return False

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: ไม่สามารถเปิดไฟล์ภาพ {image_path}")
        return False

    faces = app.get(img)
    if len(faces) == 0:
        print(f"คำเตือน: ไม่พบใบหน้าในรูป {image_path}")
        return False

    # เก็บ embedding ที่ตรวจพบ (เลือกใบหน้าที่ใหญ่ที่สุด/ชัดที่สุด)
    faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]), reverse=True)
    face_emb = faces[0].embedding.tolist()

    register_person(person_id, name, details, [face_emb])
    print(f"บันทึกประวัติสำเร็จ: {name} (ID: {person_id})")
    return True

def register_from_camera(person_id, name, details):
    app = init_insightface()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: ไม่สามารถเปิดกล้องได้")
        return False

    print("--------------------------------------------------")
    print("เปิดกล้องแล้ว: หันหน้าเข้ากล้องตรงๆ")
    print("กด 's' หรือ 'Space' เพื่อบันทึกใบหน้า")
    print("กด 'q' เพื่อยกเลิก")
    print("--------------------------------------------------")

    captured_emb = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = app.get(frame)
        display_frame = frame.copy()

        for face in faces:
            bbox = face.bbox.astype(int)
            cv2.rectangle(display_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            cv2.putText(display_frame, "Face Detected - Press [S] to Save", (bbox[0], bbox[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Register Face - Press 's' to Save", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') or key == 32:
            if len(faces) > 0:
                captured_emb = faces[0].embedding.tolist()
                break
            else:
                print("ยังไม่พบใบหน้า กรุณาปรับมุมมอง")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if captured_emb is not None:
        register_person(person_id, name, details, [captured_emb])
        print(f"บันทึกข้อมูลเรียบร้อย: {name} (ID: {person_id})")
        return True
    return False

if __name__ == "__main__":
    print("=== ระบบบันทึกใบหน้าและประวัติบุคคล ===")
    p_id = input("รหัสประจำตัว (ID/Code เช่น P001): ").strip()
    p_name = input("ชื่อ-นามสกุล: ").strip()
    p_role = input("ตำแหน่ง/ความสัมพันธ์ (เช่น วิศวกร, ผู้บริหาร, สมาชิก): ").strip()
    p_dept = input("แผนก/สังกัด: ").strip()
    p_notes = input("บันทึกเพิ่มเติม/ประวัติ: ").strip()

    details = {
        "ตำแหน่ง": p_role,
        "สังกัด": p_dept,
        "ประวัติย่อ": p_notes
    }

    choice = input("เลือกวิธีบันทึกใบหน้า [1] ถ่ายจากกล้องเว็บแคม [2] ระบุที่อยู่ไฟล์ภาพ: ").strip()
    if choice == "2":
        img_path = input("ใส่ Path ของรูปภาพ (เช่น faces/john.jpg): ").strip()
        register_from_image(img_path, p_id, p_name, details)
    else:
        register_from_camera(p_id, p_name, details)
