import base64
import io
import cv2
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

app = FastAPI(title="Enhance Tool API", version="1.0")

class EnhanceRequest(BaseModel):
    image_base64: str  # ảnh đầu vào (PNG/JPEG) dạng base64

def jpeg_base64_from_array(arr: np.ndarray, quality: int = 90) -> str:
    # BGR -> RGB trước khi ghi JPEG bằng Pillow cho màu chuẩn
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_im.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def enhance_pipeline(bgr: np.ndarray) -> np.ndarray:
    # 1) Tăng chi tiết: unsharp mask nhẹ
    blur = cv2.GaussianBlur(bgr, (0, 0), 1.2)
    sharp = cv2.addWeighted(bgr, 1.35, blur, -0.35, 0)

    # 2) Làm sạch nhiễu mịn
    denoised = cv2.fastNlMeansDenoisingColored(sharp, None, 3, 3, 7, 21)

    # 3) Cải thiện tương phản cục bộ (CLAHE trên kênh L)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

    # 4) Cân bằng trắng đơn giản (Gray World)
    avg_b, avg_g, avg_r = np.mean(out[:, :, 0]), np.mean(out[:, :, 1]), np.mean(out[:, :, 2])
    avg = (avg_b + avg_g + avg_r) / 3.0 + 1e-6
    gain_b, gain_g, gain_r = avg / avg_b, avg / avg_g, avg / avg_r
    out = cv2.merge([
        np.clip(out[:, :, 0] * gain_b, 0, 255).astype(np.uint8),
        np.clip(out[:, :, 1] * gain_g, 0, 255).astype(np.uint8),
        np.clip(out[:, :, 2] * gain_r, 0, 255).astype(np.uint8),
    ])

    return out

@app.get("/")
def root():
    return {"message": "Enhance Tool API is running!"}

# Cho AI Studio lấy schema OpenAPI
@app.get("/openapi.yaml")
def serve_openapi():
    return FileResponse("openapi.yaml", media_type="text/yaml")

@app.post("/enhance")
def enhance(req: EnhanceRequest):
    try:
        img_bytes = base64.b64decode(req.image_base64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr is None:
            return JSONResponse(status_code=400, content={"error": "Invalid image data"})

        out = enhance_pipeline(bgr)
        enhanced_b64 = jpeg_base64_from_array(out, quality=92)
        return {"enhanced_base64": enhanced_b64}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
