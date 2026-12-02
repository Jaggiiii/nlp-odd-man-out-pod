import json
import os
import yaml
import numpy as np
import gensim.downloader as api

with open("params.yaml") as f:
    params = yaml.safe_load(f)

os.environ["GENSIM_DATA_DIR"] = params["cache_dir"]
wv = api.load(params["embedding_model"])

predictions = []
for case in params["test_cases"]:
    words = [w.strip().lower() for w in case["words"]]
    expected = case["expected"].strip().lower()
    vecs = [wv[w] / np.linalg.norm(wv[w]) for w in words]

    scores = []
    for i, word in enumerate(words):
        others = [vecs[j] for j in range(len(vecs)) if j != i]
        center = np.mean(others, axis=0)
        center = center / np.linalg.norm(center)
        sim = float(np.dot(vecs[i], center))
        scores.append({"word": word, "similarity": round(sim, 4)})

    scores.sort(key=lambda x: x["similarity"])
    odd = scores[0]["word"]

    predictions.append({
        "words": words,
        "expected": expected,
        "predicted": odd,
        "correct": odd == expected,
        "margin": round(scores[1]["similarity"] - scores[0]["similarity"], 4),
        "scores": scores
    })

os.makedirs("outputs", exist_ok=True)
with open("outputs/predictions.json", "w") as f:
    json.dump(predictions, f, indent=2)

print("Saved -> outputs/predictions.json")
