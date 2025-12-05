# H:\xulyanh\src\gui_fruit_detector.py
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
from detector import FruitDetector, preprocess_image, remove_background_grabcut, remove_background_u2net_placeholder
import threading
import os

MODEL_PATH = r"H:\xulyanh\models\fruit_detector2\weights\best.pt"
if not os.path.exists(MODEL_PATH):
    import glob
    found = glob.glob(r"H:\xulyanh\models\**\best.pt", recursive=True)
    if found:
        MODEL_PATH = found[0]

class FruitGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Ứng dụng Nhận Diện Hoa Quả (YOLOv8 + Preprocess + BG Remove)")
        self.root.geometry("980x780")

        self.detector = FruitDetector(MODEL_PATH)
        self.panel = tk.Label(root)
        self.panel.pack(pady=10)

        # Controls
        ctrl = tk.Frame(root)
        ctrl.pack(pady=6)
        tk.Button(ctrl, text="📷 Mở Webcam", command=self.run_webcam, bg="#4CAF50", fg="white", font=("Arial", 12)).pack(side="left", padx=6)
        tk.Button(ctrl, text="🖼️ Chọn Ảnh", command=self.choose_image, bg="#2196F3", fg="white", font=("Arial", 12)).pack(side="left", padx=6)
        tk.Button(ctrl, text="❌ Thoát", command=root.quit, bg="#f44336", fg="white", font=("Arial", 12)).pack(side="left", padx=6)

        # Options
        opts = tk.Frame(root)
        opts.pack(pady=6)
        self.bg_var = tk.BooleanVar(value=False)
        tk.Checkbutton(opts, text="Làm mờ nền (GrabCut)", variable=self.bg_var).pack(side="left", padx=6)
        self.u2net_var = tk.BooleanVar(value=False)
        tk.Checkbutton(opts, text="Dùng U2Net (nếu có)", variable=self.u2net_var).pack(side="left", padx=6)
        self.prep_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Tiền xử lý (lọc nhiễu, làm nét)", variable=self.prep_var).pack(side="left", padx=6)

    def process_image(self, img):
        img_proc = img.copy()
        # Preprocess
        if self.prep_var.get():
            img_proc, scale = preprocess_image(img_proc, max_dim=1200)
        # Background removal nhẹ
        if self.bg_var.get():
            try:
                if self.u2net_var.get():
                    _, mask = remove_background_u2net_placeholder(img_proc)
                else:
                    _, mask = remove_background_grabcut(img_proc)
                mask_inv = cv2.bitwise_not(mask)
                background = cv2.GaussianBlur(img_proc, (21,21), 0)
                img_proc = cv2.bitwise_and(img_proc, img_proc, mask=mask) + cv2.bitwise_and(background, background, mask=mask_inv)
            except Exception as e:
                print("BG removal lỗi:", e)
        return img_proc

    def print_detections(self, classes, scores):
        if len(classes) > 0:
            print("✅ Phát hiện hoa quả:")
            for cls, score in zip(classes, scores):
                print(f" - {cls}: {score*100:.1f}%")
        else:
            print("❌ Không phát hiện được hoa quả nào")

    def choose_image(self):
        path = filedialog.askopenfilename(title="Chọn ảnh cần nhận diện", filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            print("Không đọc được ảnh")
            return

        img_proc = self.process_image(img)

        # Detect YOLO
        img_rgb = cv2.cvtColor(img_proc, cv2.COLOR_BGR2RGB)
        boxes, scores, classes = self.detector.detect_tiled(img_rgb, tile_size=(640,640), overlap=0.2, conf=0.25)

        self.print_detections(classes, scores)

        # Vẽ boxes
        out = self.detector.draw_boxes(img_proc, boxes, scores, classes)
        # Hiển thị
        out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        out_pil = Image.fromarray(out_rgb).resize((900,620), Image.LANCZOS)
        out_tk = ImageTk.PhotoImage(out_pil)
        self.panel.config(image=out_tk)
        self.panel.image = out_tk

    def run_webcam(self):
        threading.Thread(target=self.webcam_loop, daemon=True).start()

    def webcam_loop(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Không mở được webcam.")
            return

        while True:
            ret, frame = cap.read()
            if not ret: break

            frame_proc = self.process_image(frame)
            frame_rgb = cv2.cvtColor(frame_proc, cv2.COLOR_BGR2RGB)
            boxes, scores, classes = self.detector.detect_tiled(frame_rgb, tile_size=(512,512), overlap=0.25, conf=0.25)

            self.print_detections(classes, scores)

            frame_out = self.detector.draw_boxes(frame_proc.copy(), boxes, scores, classes)
            cv2.imshow("Nhận diện hoa quả (Nhấn Q để thoát)", frame_out)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    root = tk.Tk()
    app = FruitGUI(root)
    root.mainloop()
