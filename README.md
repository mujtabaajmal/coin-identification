# World Coin Recognition

An end-to-end machine learning system that identifies world coins from images, extracts the mint year using OCR, and returns structured metadata such as country, denomination, diameter, and weight.

---

## Features

- Image classification using **EfficientNet-B3** (via `timm`)
- OCR-based year extraction using **EasyOCR**
- Metadata lookup via structured CSV dataset
- REST API built with **FastAPI**
- Interactive UI using **Gradio**
- Docker support for reproducible deployment

---

## System Pipeline
```
Input Image → Classifier → OCR → Metadata Lookup → API Response
```

1. Input coin image
2. Classifier predicts coin class
3. OCR extracts year from image
4. Metadata lookup retrieves coin specifications
5. API returns structured result

---

## Project Structure
```
coin-classifier/
│
├── api/           # FastAPI backend
├── app/           # Gradio UI
├── src/           # Model + preprocessing logic
├── data/          # Metadata files (CSV, JSON)
├── models/        # Trained weights (not tracked)
│
├── requirements.txt
├── Dockerfile
├── README.md
└── .gitignore
```

---

## Model

| Property     | Detail              |
|--------------|---------------------|
| Architecture | EfficientNet-B3     |
| Framework    | PyTorch (`timm`)    |
| Task         | Multi-class image classification |


---

## Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/your-username/coin-classifier.git
cd coin-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the API
```bash
python api/api.py
```

Visit the interactive docs at: `http://127.0.0.1:8000/docs`

### 4. Run the UI
```bash
python app/gradio_app.py
```

---

## Docker (Recommended)

### Build the image
```bash
docker build -t coin-classifier .
```

### Run the container
```bash
docker run -p 8000:8000 coin-classifier
```

---

## Example Output
```json
{
  "coin": "1 Euro",
  "country": "Germany",
  "year": "2015",
  "diameter_mm": 23.25,
  "weight_g": 7.5
}
```

---

## Notes

- Model weights are **not included** in this repository
- Download them separately and place in the `models/` directory

---

## Future Improvements

- [ ] Improve classification accuracy with a larger dataset
- [ ] Add real-time mobile inference support
- [ ] Enhance OCR robustness for worn or damaged coins
- [ ] Deploy as a cloud-hosted API

---

## License

This project is for educational and portfolio purposes.