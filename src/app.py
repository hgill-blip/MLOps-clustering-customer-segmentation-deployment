import os
import pickle
from flask import Flask, jsonify

app = Flask(__name__)

# ---- Load models at startup ----
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

models = {}

for file in os.listdir(MODEL_DIR):
    if file.endswith(".pkl"):
        path = os.path.join(MODEL_DIR, file)

        with open(path, "rb") as f:
            models[file] = pickle.load(f)

print(f"Loaded {len(models)} models from {MODEL_DIR}")

# ---- Health endpoint ----
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

# ---- Run server ----
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host="0.0.0.0", port=port)