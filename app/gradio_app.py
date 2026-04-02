import os, json
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from timm import create_model
import gradio as gr
import easyocr
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(BASE_DIR, "best_efficientnet_b3_v2.pth")
CAT_JSON  = os.path.join(BASE_DIR, "cat_to_name.json")
CSV_PATH  = os.path.join(BASE_DIR, "coin_specs.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(CAT_JSON) as f:
    cat_to_name_raw = json.load(f)

specs_df = pd.read_csv(CSV_PATH).fillna("")
coin_specs = {str(row["coin_name"]): row.to_dict() for _, row in specs_df.iterrows()}

checkpoint = torch.load(CKPT_PATH, map_location=device)
num_classes = len(checkpoint["classes"])
model = create_model("efficientnet_b3", pretrained=False, num_classes=num_classes)
model.load_state_dict(checkpoint["model_state"])
model.float().eval().to(device)

if "classes" in checkpoint:
    train_classes = checkpoint["classes"]
    cat_to_name = {
        str(i): cat_to_name_raw[str(train_classes[i])]
        for i in range(len(train_classes))
        if str(train_classes[i]) in cat_to_name_raw
    }
else:
    cat_to_name = cat_to_name_raw

val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

reader = easyocr.Reader(['en'])

def normalize_for_csv(name: str) -> str:
    try:
        parts = [p.strip() for p in name.split(",")]
        if len(parts) >= 2:
            denom, currency = parts[0], parts[1]
            return f"{denom} ({currency})"
        return name
    except:
        return name

def extract_date_from_image(image: Image.Image) -> str:
    img_np = np.array(image)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    enhanced = cv2.convertScaleAbs(denoised, alpha=1.4, beta=10)
    results = reader.readtext(enhanced)

    candidates = []
    for (_, text, conf) in results:
        digits = "".join([c for c in text if c.isdigit()])
        if len(digits) == 4 and 1800 < int(digits) < 2100:
            candidates.append((digits, conf))
    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    results = reader.readtext(img_np)
    for (_, text, conf) in results:
        digits = "".join([c for c in text if c.isdigit()])
        if len(digits) == 4 and 1800 < int(digits) < 2100:
            return digits
    return "No year detected"

def stable_softmax(logits, temp=1.0):
    logits = logits / temp
    logits = logits - logits.max(dim=1, keepdim=True)[0]
    exps = torch.exp(logits)
    return exps / exps.sum(dim=1, keepdim=True)

def predict(image):
    img = image.convert("RGB")
    x = val_tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = stable_softmax(logits).cpu().numpy()[0]
    idx = int(probs.argmax())
    conf = float(probs[idx])
    label = str(idx)
    coin_name = cat_to_name.get(label, "Unknown Coin")
    csv_key = normalize_for_csv(coin_name)
    year = extract_date_from_image(img)
    info = coin_specs.get(csv_key, {})
    return {
        "Predicted Label": label,
        "Coin Name": coin_name,
        "Confidence": f"{conf*100:.2f}%",
        "Detected Year": year,
        "Country": info.get("country", "Unknown"),
        "Denomination": info.get("denomination", "Unknown"),
        "Composition": info.get("composition", "Unknown"),
        "Diameter (mm)": info.get("diameter_mm", "Unknown"),
        "Thickness (mm)": info.get("thickness_mm", "Unknown"),
        "Weight (g)": info.get("weight_g", "Unknown"),
        "Mint Years": f"{info.get('mint_year_start', '')} - {info.get('mint_year_end', '')}",
        "Note": info.get("note", "No description available")
    }

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a Coin Image"),
    outputs="json",
    title="World Coin Classifier",
    description="Identify coin type, read year via OCR, and show official specs."
)
if __name__ == "__main__":
    iface.launch()
