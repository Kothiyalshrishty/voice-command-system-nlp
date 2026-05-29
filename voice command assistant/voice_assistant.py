import speech_recognition as sr
import webbrowser
import subprocess
import torch
import json
from transformers import BertTokenizer, BertForSequenceClassification

# Load trained model
model_path = "./intent_model"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

# Load label mapping
with open(f"{model_path}/labels.json", "r") as f:
    id2label = json.load(f)

def classify_intent(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted = torch.argmax(logits, dim=1).item()
        return id2label[str(predicted)]

def execute_command(intent):
    print(f"🔍 Intent: {intent}")
    if intent == "open_youtube":
        webbrowser.open("https://www.youtube.com")
    elif intent == "open_camera":
        subprocess.run("start microsoft.windows.camera:", shell=True)
    elif intent == "open_calculator":
        subprocess.run("calc", shell=True)
    elif intent == "open_chrome":
        subprocess.run("start chrome", shell=True)
    elif intent == "open_files":
        subprocess.run("explorer", shell=True)
    elif intent == "shutdown":
        print("⚠️ Shutdown skipped for safety.")
    else:
        print("❌ Unknown intent.")

def listen_and_execute():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 Say a command...")
        audio = recognizer.listen(source)

        try:
            text = recognizer.recognize_google(audio)
            print(f"🗣️ You said: {text}")
            intent = classify_intent(text)
            execute_command(intent)
        except sr.UnknownValueError:
            print("❌ Could not understand audio.")
        except sr.RequestError as e:
            print(f"❌ Speech recognition error: {e}")

if __name__ == "__main__":
    listen_and_execute()
