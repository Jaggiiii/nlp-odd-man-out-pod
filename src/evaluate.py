import json

with open("outputs/predictions.json") as f:
    predictions = json.load(f)

total = len(predictions)
correct = sum(1 for p in predictions if p["correct"])
avg_margin = sum(p["margin"] for p in predictions) / total

metrics = {
    "accuracy": round(correct / total, 4),
    "correct_count": correct,
    "total_cases": total,
    "avg_confidence_margin": round(avg_margin, 4)
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Metrics:", json.dumps(metrics, indent=2))
