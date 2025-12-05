# src/test_model.py
import cv2
from ultralytics import YOLO
import glob
import os

MODEL_PATH = r"H:\xulyanh\models\fruit_detector2\weights\best.pt"
TEST_IMAGES = r"H:\xulyanh\dataset\test\images\*.jpg"
SAVE_DIR = r"H:\xulyanh\test_outputs"

os.makedirs(SAVE_DIR, exist_ok=True)

def test_some_images():
    model = YOLO(MODEL_PATH)
    paths = glob.glob(TEST_IMAGES)

    print(f"🔍 Đang test {len(paths)} ảnh...")

    for p in paths[:10]:  # test 10 ảnh đầu
        img = cv2.imread(p)
        results = model.predict(img, conf=0.25, iou=0.45)

        annotated = results[0].plot()  # YOLO tự vẽ box

        out_path = os.path.join(SAVE_DIR, os.path.basename(p))
        cv2.imwrite(out_path, annotated)
        print("👉 Lưu:", out_path)

    print("✅ Test xong! Kiểm tra thư mục:", SAVE_DIR)


if __name__ == "__main__":
    test_some_images()
