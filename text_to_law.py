import torch
import pandas as pd
from pdf_to_text import extract_text_from_pdf
from summarize import summarize_rent_agreement
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# ----------------------------
# Load Dataset and (optional) Model/Embeddings
# ----------------------------
DATASET_PATH = "law_dataset_processed.csv"
MODEL_PATH = "models/law_embeddings.pt"   # adjust your path

# Load dataset
law_df = pd.read_csv(DATASET_PATH)

# Try loading .pt file (could be embeddings or model state_dict)
try:
    law_embeddings = torch.load(MODEL_PATH, map_location="cpu")
    print("✅ Loaded law_embeddings.pt successfully. Type:", type(law_embeddings))
except Exception as e:
    print("⚠️ Could not load embeddings/model:", e)
    law_embeddings = None

# ----------------------------
# Helper: Exact Match
# ----------------------------
def match_laws_in_text(text, dataset):
    matches = []
    for _, row in dataset.iterrows():
        act = str(row["act_title"]).lower()
        section = str(row["section"]).lower()
        law = str(row["law"]).lower()

        if act in text.lower() or section in text.lower() or law in text.lower():
            matches.append({
                "act_title": row["act_title"],
                "section": row["section"],
                "law": row["law"]
            })
    return matches

# ----------------------------
# Helper: Top-5 similarity using embeddings or TF-IDF
# ----------------------------
def top_law_matches(text, dataset, embeddings=None, top_n=5):
    text_lower = text.lower()
    
    if embeddings is not None and isinstance(embeddings, torch.Tensor):
        # Compute cosine similarity with law embeddings
        # embeddings shape: (num_laws, embedding_dim)
        # Example: assume we have TF-IDF features or precomputed BERT embeddings
        # Here we simulate TF-IDF for demonstration
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(dataset['law'].astype(str))
        text_vec = vectorizer.transform([text_lower])
        sims = cosine_similarity(text_vec, tfidf_matrix).flatten()
        
        # Get top-n indices
        top_indices = sims.argsort()[-top_n:][::-1]
        top_matches = []
        for idx in top_indices:
            top_matches.append({
                "act_title": dataset.iloc[idx]["act_title"],
                "section": dataset.iloc[idx]["section"],
                "law": dataset.iloc[idx]["law"],
                "score": sims[idx]
            })
        return top_matches
    else:
        # Fallback: exact matches
        exact_matches = match_laws_in_text(text, dataset)
        for m in exact_matches:
            m["score"] = 1.0  # assign dummy score for display
        return exact_matches[:top_n]  # limit to top 5 if many

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    pdf_path = "Agreement.pdf"
    text = extract_text_from_pdf(pdf_path)

    # Summarize
    summary = summarize_rent_agreement(text, file_name="Agreement.pdf")

    print("\n--- Rent Agreement Summary ---")
    print(f"File: {summary['file_info']['name']}")
    print(f"Date: {summary['date_of_document']}")
    print(f"Type: {summary['file_info']['type']}")
    print(f"Licensor: {summary['parties']['licensor']}")
    print(f"Tenant: {summary['parties']['tenant']}")
    print(f"Premises: {summary['premises']}")
    print(f"Deposit: {summary['deposit_amount']}")
    print(f"Monthly Rent: {summary['monthly_rent']}")
    print(f"Duration: {summary['duration']}")

    print("\n--- Risks ---")
    for key, value in summary["risk_assessment"].items():
        print(f"{key}: {value}")

    # ----------------------------
    # Top-5 Law Matches
    # ----------------------------
    print("\n--- Top 5 Matching Laws & Sections ---")
    law_matches = top_law_matches(text, law_df, embeddings=law_embeddings, top_n=5)
    if law_matches:
        for m in law_matches:
            print(f"[{m['score']:.4f}] Act: {m['act_title']} | Section: {m['section']}")
            # print(f"    {m['law']}\n")
    else:
        print("No matches found.")
