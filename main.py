from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq
import os

from fastapi.responses import HTMLResponse

app = FastAPI()

class TextInput(BaseModel):
    text: str

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

@app.post("/classify")
def classify_emotion(data: TextInput):
    prompt = f"""
Classify the following text into exactly ONE of these labels:
happiness, sadness, anger, fear, surprise, disgust, neutral

Rules:
- Output ONLY the label
- No explanation

Text:
{data.text}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    label = response.choices[0].message.content.strip().lower()
    return {"emotion": label}

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
        <head>
            <title>Emotion Classifier</title>
        </head>
        <body style="font-family: Arial; max-width: 600px; margin: 40px;">
            <h2>Emotion Classifier</h2>
            <p>Enter text below:</p>

            <textarea id="text" rows="5" style="width: 100%;"></textarea><br><br>
            <button onclick="classify()">Classify Emotion</button>

            <h3 id="result"></h3>

            <script>
                async function classify() {
                    const text = document.getElementById("text").value;

                    const response = await fetch("/classify", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ text })
                    });

                    const data = await response.json();
                    document.getElementById("result").innerText =
                        "Emotion: " + data.emotion;
                }
            </script>
        </body>
    </html>
    """

