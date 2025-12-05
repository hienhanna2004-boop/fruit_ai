# src/train_detect.py
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")  # model nhẹ để train nhanh
    model.train(
    data="H:/xulyanh/dataset/data.yaml",
    epochs=1,
    imgsz=640,
    batch=16,
    name="fruit_detector",
    project="H:/xulyanh/models",
    device="cpu"   # <-- đổi từ 0 sang "cpu"
)

    print("✅ Training xong. Model lưu tại H:/xulyanh/models/fruit_detector/weights/best.pt")
