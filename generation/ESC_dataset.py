import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



def load_json_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def process_emotional_support_data(json_data):
    processed_data = []

    for scene_data in json_data:
        # print(scene_data)
        dialogue = []
        for content in scene_data["content"]:
            if "User" in content:
                dialogue.append({"role": "user", "text": content["User"]})
            if "AI" in content:
                strategy = content.get("AI Strategy", "")
                dialogue.append({"role": "ai", "strategy": strategy, "text": content["AI"]})



        processed_data.append({
            "scene": scene_data["scene"],
            "description": scene_data["description"],
            "dialogue": dialogue
        })


    return processed_data



def evaluate_similarity(original_texts, generated_texts):

    combined_texts = original_texts + generated_texts
    vectorizer = TfidfVectorizer().fit_transform(combined_texts)
    vectors = vectorizer.toarray()
    similarity_matrix = cosine_similarity(vectors[:len(original_texts)], vectors[len(original_texts):])
    return similarity_matrix.mean()
