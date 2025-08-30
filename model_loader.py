# model_loader.py
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import pandas as pd

MODEL_PATH = "models\law_embeddings.pt"
DATASET_PATH = "law_dataset_processed.csv"

# Load dataset
law_df = pd.read_csv(DATASET_PATH)

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Load trained model
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=len(law_df))
state_dict = torch.load(MODEL_PATH, map_location=torch.device("cpu"))
model.load_state_dict(state_dict)
model.eval()


def predict_law(text, top_k=3):
    """Predict the most relevant law/section for given text using trained model"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1).squeeze()

    top_k_indices = torch.topk(probs, top_k).indices.tolist()

    results = []
    for idx in top_k_indices:
        results.append({
            "act_title": law_df.iloc[idx]["act_title"],
            "section": law_df.iloc[idx]["section"],
            "law": law_df.iloc[idx]["law"],
            "confidence": float(probs[idx].item())
        })
    return results
