from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Load ML model and TF-IDF
model = joblib.load("smishing_model.pkl")
tfidf = joblib.load("tfidf_vector.pkl")

# Define request body
class SMS(BaseModel):
    text: str

# Initialize FastAPI
app = FastAPI()

@app.get("/")
def root():
    return {"message": "Smishing Detection API Running"}

@app.post("/predict")
def predict_sms(sms: SMS):
    X = tfidf.transform([sms.text])
    prediction = model.predict(X)[0]
    return {"prediction": prediction}
