from fastapi import FastAPI, UploadFile, File
from predict import make_prediction

app = FastAPI()

@app.post("/predict/")
async def predict_ecg(file: UploadFile = File(...)):
    #process uploaded file
    image_path = f"temp/{file.filename}"
    with open(image_path, "wb") as f:
        f.write(await file.read())
    
    #make prediction using the model
    prediction = make_prediction(image_path)
    
    return {"prediction": prediction}