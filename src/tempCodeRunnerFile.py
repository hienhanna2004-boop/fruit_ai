# H:\xulyanh\src\gui_fruit_detector.py
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
from detector import FruitDetector, preprocess_image, remove_background_grabcut, remove_background_u2net_placeholder
import threading
import os
import sys

# ==========================================================
# CLASS ẨN TOÀN BỘ PRINT / LOG
# ==========================================================
class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

# ==========================================================
# MODEL PATH
# ==========================================================
MODEL_PATH = r"H:\xulyanh\models\fruit_detector2\weights\best.pt"
if not os.path.exists(MODEL_PATH):
    import glob
    found = glob.glob(r"H:\xulyanh\models\**\best.pt", recursive=True)
    if found:
        MODEL_PATH = found[0]


# ==========================================================
# GUI CHÍNH
# ==========================================================
class FruitGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Ứng dụng Nhận Diện Hoa Quả (YOLOv8 + Preprocess + BG Remove)")
        self.root.geometry("980x780")

        # Load detector
        with HiddenPrints():  # tránh YOLO print khi load model
            self.detector = FruitDetector(MODEL_PATH)

        self.panel = tk.Label(root)
        self.panel.pack(pady=10)

        # Control buttons
        ctrl = tk.Frame(root)
        ctrl.pack(pady=6)
        tk.Button(ctrl, text="📷 Mở Webcam", command=self.run_webcam,
                  bg="#4CAF50", fg="white", font=("Arial", 12)).pack(side="left", padx=6)
        tk.Button(ctrl, text="🖼️ Chọn Ảnh", command=self.choose_image,
                  bg="#2196F3", fg="white", font=("Arial", 12)).pack(side="left", padx=6)
        tk.Button(ctrl, text="❌ Thoát", command=root.quit,
                  bg="#f44336", fg="white", font=("Arial", 12)).pack(side="left", padx=6)

        # Options
        opts = tk.Frame(root)
        opts.pack(pady=6)
        self.bg_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Tách nền (GrabCut)", variable=self.bg_var).pack(side="left", padx=6)

        self.u2net_var = tk.BooleanVar(value=False)
        tk.Checkbutton(opts, text="Dùng U2Net (nếu có)", variable=self.u2net_var).pack(side="left", padx=6)

        self.prep_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Tiền xử lý (lọc nhiễu, làm nét)", variable=self.prep_var).pack(side="left", padx=6)


    # ==========================================================
    # XỬ LÝ ẢNH TĨNH
    # ==========================================================
    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh cần nhận diện",
            filetypes=[("Image files", "*.jpg *.jpeg *.png")]
        )
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            print("Không đọc được ảnh")
            return

        img_proc = img.copy()

        # 1. Preprocess
        if self.prep_var.get():
            img_proc, scale = preprocess_image(img_proc, max_dim=1200)
        else:
            scale = 1.0

        # 2. Background removal
        if self.bg_var.get():
            try:
                if self.u2net_var.get():
                    img_proc_masked, mask = remove_background_u2net_placeholder(img_proc)
                else:
                    img_proc_masked, mask = remove_background_grabcut(img_proc)

                img_proc = cv2.bitwise_and(img_proc, img_proc, mask=mask)
            except Exception as e:
                print("BG removal lỗi:", e)
                img_proc = img.copy()

        # 3. YOLO detect (ẩn log)
        img_rgb = cv2.cvtColor(img_proc, cv2.COLOR_BGR2RGB)

        with HiddenPrints():
            boxes, scores, classes = self.detector.detect_tiled(
                img_rgb,
                tile_size=(640, 640),
                overlap=0.2,
                conf=0.25,
                use_preprocess=False,
                use_bg_removal=False
            )

        if len(boxes) > 0:
            out = self.detector.draw_boxes(img_proc, boxes, scores, classes)
        else:
            out = img_proc
            print("❗ Không phát hiện được hoa quả nào")

        # Show to Tkinter
        out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        out_pil = Image.fromarray(out_rgb)
        out_pil = out_pil.resize((900, 620), Image.LANCZOS)
        out_tk = ImageTk.PhotoImage(out_pil)

        self.panel.config(image=out_tk)
        self.panel.image = out_tk


    # ==========================================================
    # WEBCAM
    # ==========================================================
    def run_webcam(self):
        t = threading.Thread(target=self.webcam_loop, daemon=True)
        t.start()


    def webcam_loop(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Không mở được webcam.")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_proc = frame.copy()

            # Preprocess
            if self.prep_var.get():
                frame_proc, scale = preprocess_image(frame_proc, max_dim=800)

            # BG removal
            if self.bg_var.get():
                try:
                    if self.u2net_var.get():
                        frame_masked, mask = remove_background_u2net_placeholder(frame_proc)
                    else:
                        frame_masked, mask = remove_background_grabcut(frame_proc)

                    frame_proc = cv2.bitwise_and(frame_proc, frame_proc, mask=mask)

                except:
                    pass

            # Detect (ẩn log)
            frame_rgb = cv2.cvtColor(frame_proc, cv2.COLOR_BGR2RGB)

            with HiddenPrints():
                boxes, scores, classes = self.detector.detect_tiled(
                    frame_rgb,
                    tile_size=(512, 512),
                    overlap=0.25,
                    conf=0.25,
                    use_preprocess=False,
                    use_bg_removal=False
                )

            frame_out = self.detector.draw_boxes(frame_proc.copy(), boxes, scores, classes)

            cv2.imshow("Nhận diện hoa quả (Nhấn Q để thoát)", frame_out)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = FruitGUI(root)
    root.mainloop()
