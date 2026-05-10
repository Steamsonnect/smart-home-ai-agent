from flask import Flask, request, jsonify
from flask_cors import CORS
from langchain_ollama import OllamaLLM
from langchain_core.output_parsers import StrOutputParser
import json

app = Flask(__name__)
CORS(app)

# --- Connect to Mistral via Ollama ---
llm = OllamaLLM(model="mistral", temperature=0.3)
parser = StrOutputParser()
chain = llm | parser

# --- In-memory device state store ---
device_states = {}


def build_sensor_context():
    if not device_states:
        return "No sensor data available yet."
    lines = []
    for key, val in device_states.items():
        if key == "temp":
            lines.append(f"Temperature: {val}°C")
        elif key == "humidity":
            lines.append(f"Humidity: {val}%")
        elif key == "air":
            lines.append(f"Air Quality Index: {val}")
        elif key == "water":
            lines.append(f"Water Tank Level: {val}%")
        elif key == "motion":
            lines.append(f"Motion Detected: {val}")
        elif key == "fan":
            lines.append(f"Fan: {'ON' if val else 'OFF'}")
        elif key == "ac":
            lines.append(f"AC: {'ON' if val else 'OFF'}")
        elif key == "motor":
            lines.append(f"Motor: {'ON' if val else 'OFF'}")
        else:
            lines.append(f"{key}: {val}")
    return "\n".join(lines)


@app.route("/api/sensors", methods=["POST"])
def receive_sensors():
    data = request.json
    device_states.update(data)
    return jsonify({"status": "ok", "received": data})


@app.route("/api/sensors", methods=["GET"])
def get_sensors():
    return jsonify(device_states)


@app.route("/api/analyze", methods=["GET"])
def analyze():
    if not device_states:
        return jsonify({"insight": "No sensor data yet. Please send sensor readings first."})
    try:
        context = build_sensor_context()
        prompt = f"""You are a smart home AI assistant. Here are the current sensor readings:

{context}

Analyze these readings and give a short, helpful summary of:
1. What needs immediate attention (if anything)
2. What looks fine
3. One recommended action

Be concise and practical."""
        result = chain.invoke(prompt)
        return jsonify({"insight": result})
    except Exception as e:
        return jsonify({"insight": f"Agent error: {str(e)}"}), 500


@app.route("/api/ask", methods=["POST"])
def ask_agent():
    question = request.json.get("question", "")
    if not question:
        return jsonify({"error": "No question provided"}), 400
    try:
        context = build_sensor_context()
        prompt = f"""You are a smart home AI assistant. Here are the current sensor readings:

{context}

User question: {question}

Answer helpfully and concisely."""
        result = chain.invoke(prompt)
        return jsonify({"answer": result})
    except Exception as e:
        return jsonify({"answer": f"Agent error: {str(e)}"}), 500


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({"status": "running", "model": "mistral", "devices": list(device_states.keys())})


if __name__ == "__main__":
    print("Smart Home AI Agent running on http://localhost:5000")
    app.run(debug=True, port=5000, host="0.0.0.0")
