from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import JSONResponse

# Tạo app FastAPI
app = FastAPI(title="Enhance Tool API", version="1.0")

# Định nghĩa model (nếu cần)
class EnhanceRequest(BaseModel):
    image_url: str

@app.get("/")
def read_root():
    return {"message": "Enhance Tool API is running!"}

@app.post("/enhance")
def enhance_image(req: EnhanceRequest):
    # Đây là nơi xử lý ảnh sau này (tạm thời trả về link)
    return {"status": "success", "enhanced_image": f"{req.image_url}?enhanced=true"}
