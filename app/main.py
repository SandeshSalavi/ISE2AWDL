from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request

import numpy as np
import joblib
import sqlite3

app = FastAPI()

# Static files
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Templates
templates = Jinja2Templates(directory="app/templates")

# Load model
model = joblib.load("app/model.pkl")

# Database
conn = sqlite3.connect("app/database.db", check_same_thread=False)

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    glucose REAL,
    bmi REAL,
    age REAL,
    bloodpressure REAL,
    prediction TEXT
)
""")

conn.commit()

# Home page
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )

# Prediction
@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    glucose: float = Form(...),
    bmi: float = Form(...),
    age: float = Form(...),
    bloodpressure: float = Form(...)
):

    data = np.array([[glucose, bmi, age, bloodpressure]])

    result = model.predict(data)

    prediction = (
        "Person is Diabetic"
        if result[0] == 1
        else "Person is Not Diabetic"
    )

    # Save history
    cursor.execute("""
    INSERT INTO history
    (glucose, bmi, age, bloodpressure, prediction)
    VALUES (?, ?, ?, ?, ?)
    """, (glucose, bmi, age, bloodpressure, prediction))

    conn.commit()

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": prediction
        }
    )

# History API
@app.get("/history")
def history():

    cursor.execute("SELECT * FROM history")

    rows = cursor.fetchall()

    return {"history": rows}