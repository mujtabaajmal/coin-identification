import io
import os
import json
import torch
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
import pandas as pd
from torchvision import transforms
from timm import create_model
import easyocr
import uvicorn
import numpy as np
import cv2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_PATH = os.path.dirname(os.path.abspath(__file__))

cat_to_name_path = os.path.join(BASE_PATH, "cat_to_name.json")
with open(cat_to_name_path, "r") as f:
    cat_to_name = json.load(f)

csv_path = os.path.join(BASE_PATH, "coin_specs.csv")
specs_df = pd.read_csv(csv_path).fillna("")
coin_specs = {str(row["coin_name"]): row.to_dict() for _, row in specs_df.iterrows()}

model_path = os.path.join(BASE_PATH, "best_efficientnet_b3_v2.pth")
checkpoint = torch.load(model_path, map_location=device)

model = create_model("efficientnet_b3", pretrained=False, num_classes=len(checkpoint["classes"]))
model.load_state_dict(checkpoint["model_state"])
model.eval().to(device)

if "classes" in checkpoint:
    train_classes = checkpoint["classes"]
    cat_to_name = {
        str(i): cat_to_name.get(str(train_classes[i]), f"Class_{i}")
        for i in range(len(train_classes))
    }

val_test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

def extract_date_from_image(image):
    """Improved OCR for coin year extraction."""
    img_np = np.array(image)
    img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    img_denoised = cv2.fastNlMeansDenoising(img_gray, h=10)
    img_enhanced = cv2.convertScaleAbs(img_denoised, alpha=1.4, beta=10)

    results = reader.readtext(img_enhanced)
    candidates = []

    for (_, text, conf) in results:
        digits = ''.join([c for c in text if c.isdigit()])
        if len(digits) == 4 and 1800 < int(digits) < 2100:
            candidates.append((digits, conf))

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    results = reader.readtext(img_np)
    for (_, text, conf) in results:
        digits = ''.join([c for c in text if c.isdigit()])
        if len(digits) == 4 and 1800 < int(digits) < 2100:
            return digits

    return "No year detected"

def normalize_for_csv(name):
    """Convert '10 Cents,Canadian Dollar,canada' → '10 Cents (Canadian Dollar)'"""
    try:
        parts = [p.strip() for p in name.split(",")]
        if len(parts) >= 2:
            denom, currency = parts[0], parts[1]
            return f"{denom} ({currency})"
        return name
    except:
        return name

app = FastAPI(
    title="World Coin Recognition API",
    version="2.2",
    description="Upload a coin image to identify its denomination, year (via OCR), "
                "and physical properties from coin_specs.csv. Powered by EfficientNet-B3 + EasyOCR."
)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # --- Read image ---
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # --- Model inference ---
        x = val_test_transforms(image).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        idx = probs.argmax()
        conf = probs[idx]
        label = str(idx)
        coin_name_raw = cat_to_name.get(label, "Unknown Coin")

        # --- Normalize name for CSV lookup ---
        csv_key = normalize_for_csv(coin_name_raw)

        # --- OCR year extraction ---
        year = extract_date_from_image(image)

        # --- Metadata lookup ---
        info = coin_specs.get(csv_key, {})

        result = {
            "coin_name": coin_name_raw,
            "confidence": f"{conf*100:.2f}%",
            "year_detected": year,
            "country": info.get("country", "Unknown"),
            "denomination": info.get("denomination", "Unknown"),
            "composition": info.get("composition", "Unknown"),
            "diameter_mm": info.get("diameter_mm", "Unknown"),
            "thickness_mm": info.get("thickness_mm", "Unknown"),
            "weight_g": info.get("weight_g", "Unknown"),
            "mint_years": f"{info.get('mint_year_start', '')} - {info.get('mint_year_end', '')}",
            "note": info.get("note", "No description available")
        }

        return JSONResponse(content=result)

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
