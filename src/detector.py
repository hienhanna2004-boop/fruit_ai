# src/detector.py
import cv2
import numpy as np
from ultralytics import YOLO
import os

def nms(boxes, scores, iou_threshold=0.45):
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep

# -------------------------
# Preprocessing utilities
# -------------------------
def adaptive_resize(img, max_dim=1200):
    """Resize image so its largest side <= max_dim, return resized image and scale factor."""
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img, 1.0
    scale = max_dim / float(max(h, w))
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img_resized, scale

def denoise(img, method='gaussian'):
    """Simple denoise - currently GaussianBlur. Extendable."""
    if method == 'gaussian':
        return cv2.GaussianBlur(img, (5,5), 0)
    return img

def sharpen(img):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)

def enhance_contrast_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def edge_fusion(img):
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 50, 120)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img, 0.85, edges, 0.15, 0)

def preprocess_image(img, max_dim=1200, do_denoise=True, do_sharpen=True, do_clahe=True, do_edgefusion=True):
    """Full preprocessing pipeline (resize, denoise, sharpen, clahe, edge fusion)."""
    img_resized, scale = adaptive_resize(img, max_dim=max_dim)
    img_p = img_resized.copy()
    if do_denoise:
        img_p = denoise(img_p)
    if do_sharpen:
        img_p = sharpen(img_p)
    if do_clahe:
        img_p = enhance_contrast_clahe(img_p)
    if do_edgefusion:
        img_p = edge_fusion(img_p)
    return img_p, scale

# -------------------------
# Background removal (GrabCut fallback)
# -------------------------
def remove_background_grabcut(img, rect=None, iterCount=3):
    """
    Remove background using GrabCut.
    - img: BGR image
    - rect: bounding rect (x,y,w,h) if None use almost whole image for initialization
    Returns: (img_no_bg, mask) where mask is 0/1
    """
    h, w = img.shape[:2]
    if rect is None:
        # a bit inset rectangle to focus on center
        rect = (int(w*0.03), int(h*0.03), int(w*0.94), int(h*0.94))
    mask = np.zeros(img.shape[:2], np.uint8)
    bgdModel = np.zeros((1,65), np.float64)
    fgdModel = np.zeros((1,65), np.float64)
    try:
        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, iterCount, cv2.GC_INIT_WITH_RECT)
    except Exception:
        # if GrabCut fails, return original
        return img, np.ones(img.shape[:2], dtype=np.uint8)
    mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
    fg = img * mask2[:, :, np.newaxis]
    # create white background
    bg = 255 * np.ones_like(img, dtype=np.uint8)
    out = bg.copy()
    out[mask2==1] = fg[mask2==1]
    return out, mask2

# placeholder for U2Net integration - currently not implemented
def remove_background_u2net_placeholder(img, model_path=None):
    # If you have a U2Net model, implement inference here and return (img_no_bg, mask)
    # For now, fallback to GrabCut
    return remove_background_grabcut(img)

# -------------------------
# Detector class
# -------------------------
class FruitDetector:
    def __init__(self, weights_path):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"weights not found: {weights_path}")
        self.model = YOLO(weights_path)
        self.names = ['Apple', 'Banana', 'Cherry', 'Cucumber', 'Grapes', 'Kiwi',
                      'Lemon', 'Mango', 'Orange', 'Pinapple', 'Tomato', 'Watermelon']

    def detect_tiled(self, img, tile_size=(640, 640), overlap=0.2, conf=0.25,
                     use_preprocess=True, use_bg_removal=False, bg_method='grabcut'):
        """
        img: BGR image (np.array)
        use_preprocess: if True, run preprocess_image on whole image first
        use_bg_removal: if True, run background removal before detect
        bg_method: 'grabcut' or 'u2net'
        Returns: boxes, scores, classes (numpy arrays)
        """

        # 1) Preprocess whole image (resize + denoise + sharpen + clahe + edge)
        scale = 1.0
        img_proc = img
        if use_preprocess:
            img_proc, scale = preprocess_image(img, max_dim=1200, do_denoise=True, do_sharpen=True, do_clahe=True, do_edgefusion=True)

        # 2) (optional) background removal
        if use_bg_removal:
            if bg_method == 'u2net':
                img_proc, mask = remove_background_u2net_placeholder(img_proc)
            else:
                img_proc, mask = remove_background_grabcut(img_proc)

        # 3) tiled detection on processed image
        h, w = img_proc.shape[:2]
        th, tw = tile_size
        stride_x = max(1, int(tw * (1 - overlap)))
        stride_y = max(1, int(th * (1 - overlap)))
        dets = []
        for y in range(0, h, stride_y):
            for x in range(0, w, stride_x):
                x2, y2 = min(x + tw, w), min(y + th, h)
                tile = img_proc[y:y2, x:x2]
                if tile.size == 0:
                    continue
                # model.predict accepts numpy image
                results = self.model.predict(tile, conf=conf, iou=0.45, verbose=False)
                r = results[0]
                if len(getattr(r, "boxes", [])) > 0:
                    for box, confv, cls in zip(r.boxes.xyxy.cpu().numpy(),
                                               r.boxes.conf.cpu().numpy(),
                                               r.boxes.cls.cpu().numpy()):
                        bx1, by1, bx2, by2 = box
                        # convert to global coordinates
                        dets.append([bx1 + x, by1 + y, bx2 + x, by2 + y, confv, int(cls)])

        if len(dets) == 0:
            return np.array([]), np.array([]), np.array([])

        dets = np.array(dets)
        boxes, scores, classes = dets[:, :4], dets[:, 4], dets[:, 5]
        keep = nms(boxes, scores)
        return boxes[keep], scores[keep], classes[keep]

    def draw_boxes(self, img, boxes, scores, classes):
        for box, score, cls in zip(boxes, scores, classes):
            x1, y1, x2, y2 = map(int, box)
            label = f"{self.names[int(cls)]} {score:.2f}"
            cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        return img
