import base64, io
from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image
import numpy as np, cv2

app = FastAPI(title=Universal Photo Enhancer)

# ====== Bộ xử lý ảnh tự động cho mọi thể loại ======
def wb_gray_world(bgr)
    x = bgr.astype(np.float32)
    b, g, r = cv2.mean(x)[3]
    k = (b + g + r)  3
    x[,,0] = k  (b + 1e-6)
    x[,,1] = k  (g + 1e-6)
    x[,,2] = k  (r + 1e-6)
    return np.clip(x, 0, 255).astype(np.uint8)

def clahe_local(bgr, clip=2.0, tile=8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def unsharp_mask(bgr, radius=1.2, amount=1.2)
    blur = cv2.GaussianBlur(bgr, (0,0), radius)
    return cv2.addWeighted(bgr, 1+amount, blur, -amount, 0)

def enhance_image(bgr)
    x = wb_gray_world(bgr)
    x = clahe_local(x)
    x = cv2.bilateralFilter(x, 0, 20, 8)
    x = unsharp_mask(x)
    return x

# ====== API cho AI Studio ======
class RequestModel(BaseModel)
    image_base64 str

class ResponseModel(BaseModel)
    enhanced_base64 str

@app.post(enhance, response_model=ResponseModel)
def enhance(req RequestModel)
    img_bytes = base64.b64decode(req.image_base64)
    img = np.array(Image.open(io.BytesIO(img_bytes)).convert(RGB))[,,-1]
    out = enhance_image(img)
    rgb = Image.fromarray(out[,,-1])
    buf = io.BytesIO()
    rgb.save(buf, format=JPEG, quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return ResponseModel(enhanced_base64=b64)
