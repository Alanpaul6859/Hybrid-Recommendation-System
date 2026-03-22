from flask import Flask, request, jsonify
import numpy as np
from src.recommender import HybridRecommender

app = Flask(__name__)

# Sample user-item matrix
data = np.array([
    [5, 0, 3, 0],
    [4, 0, 0, 2],
    [0, 5, 4, 0],
    [0, 4, 0, 5]
])

model = HybridRecommender()
model.fit(data)

@app.route("/")
def home():
    return "Hybrid Recommendation API Running"

@app.route("/recommend", methods=["POST"])
def recommend():
    user_id = int(request.json["user_id"])
    recs = model.recommend(user_id)
    return jsonify({"recommendations": recs})

if __name__ == "__main__":
    app.run(debug=True)
