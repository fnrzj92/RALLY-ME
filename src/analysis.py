import os
import json
import numpy as np

REF_FILE = "reference_pose.json"

def calculate_angle(a, b, c):
    """세 점 a, b, c가 있을 때 가운데 점 b의 각도(0~180도)를 계산"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def load_reference():
    if os.path.exists(REF_FILE):
        try:
            with open(REF_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ 기준 자세 불러오기 실패: {e}")
    return None

def save_reference(data):
    try:
        with open(REF_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"✅ 기준 자세 저장 완료 ({REF_FILE}): {data}")
    except Exception as e:
        print(f"❌ 기준 자세 저장 실패: {e}")