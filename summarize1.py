import spacy
import re

nlp = spacy.load("en_core_web_sm")

def summarize_rent_agreement(document_text: str, file_name: str = "Unknown File") -> dict:
    """
    Summarizes different types of legal/business agreements using NER + heuristics.
    Handles: Rent/Lease, Employment, Loan, NDA, Partnership, Purchase/Sale, etc.
    """

    # Base summary
    summary = {
        "file_info": {
            "name": file_name,
            "type": "Unknown",
        },
        "date_of_document": "Not Found",
        "parties": [],
        "key_terms": [],
        "risk_assessment": {}
    }

    # --- Document Type Detection ---
    text_lower = document_text.lower()
    if re.search(r"\b(rent agreement|lease agreement|tenancy agreement)\b", text_lower):
        doc_type = "Rent/Lease Agreement"
    elif re.search(r"\b(employment|job agreement|service contract)\b", text_lower):
        doc_type = "Employment Agreement"
    elif re.search(r"\b(loan agreement|promissory note)\b", text_lower):
        doc_type = "Loan Agreement"
    elif re.search(r"\b(non-disclosure agreement|nda)\b", text_lower):
        doc_type = "Non-Disclosure Agreement (NDA)"
    elif re.search(r"\b(partnership agreement)\b", text_lower):
        doc_type = "Partnership Agreement"
    elif re.search(r"\b(purchase agreement|sale deed|bill of sale)\b", text_lower):
        doc_type = "Purchase/Sale Agreement"
    elif re.search(r"\b(power of attorney)\b", text_lower):
        doc_type = "Power of Attorney"
    elif re.search(r"\b(terms and conditions|terms of service)\b", text_lower):
        doc_type = "Terms and Conditions"
    elif re.search(r"\b(will and testament|last will)\b", text_lower):
        doc_type = "Will and Testament"
    else:
        doc_type = "General Agreement/Contract"

    summary["file_info"]["type"] = doc_type

    # --- NER Extraction ---
    doc = nlp(document_text)
    dates = [ent.text for ent in doc.ents if ent.label_ == "DATE"]
    people = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    money = [ent.text for ent in doc.ents if ent.label_ == "MONEY"]
    locations = [ent.text for ent in doc.ents if ent.label_ in ["GPE", "LOC"]]

    # Date
    if dates:
        summary["date_of_document"] = dates[0]

    # Parties (persons + orgs)
    summary["parties"] = people + orgs

    # Dynamic field filling based on document type
    if doc_type == "Rent/Lease Agreement":
        if locations:
            summary["premises"] = locations[0]
        if len(money) >= 1:
            summary["deposit_amount"] = money[0]
        if len(money) >= 2:
            summary["monthly_rent"] = money[1]

    elif doc_type == "Employment Agreement":
        if orgs:
            summary["employer"] = orgs[0]
        if people:
            summary["employee"] = people[0]
        if money:
            summary["salary"] = money[0]

    elif doc_type == "Loan Agreement":
        if people:
            summary["borrower"] = people[0]
        if len(people) >= 2:
            summary["lender"] = people[1]
        if money:
            summary["loan_amount"] = money[0]

    elif doc_type == "Non-Disclosure Agreement (NDA)":
        summary["confidentiality_terms"] = "Confidentiality clauses likely present."

    elif doc_type == "Partnership Agreement":
        summary["partners"] = people or orgs

    elif doc_type == "Purchase/Sale Agreement":
        if people or orgs:
            summary["buyer"] = (people + orgs)[0]
        if len(people + orgs) >= 2:
            summary["seller"] = (people + orgs)[1]
        if money:
            summary["transaction_value"] = money[0]

    # --- Risk Keyword Detection ---
    RISK_KEYWORDS = [
        "unlimited liability", "personal guarantee", "non-compete",
        "confidentiality breach", "penalty", "termination",
        "indemnification", "force majeure", "breach of contract",
        "liquidated damages", "arbitration", "governing law"
    ]
    found_risks = []
    for keyword in RISK_KEYWORDS:
        if keyword in text_lower:
            found_risks.append(keyword)

    if found_risks:
        summary["risk_assessment"]["summary"] = "⚠️ Potentially risky clauses identified."
        summary["risk_assessment"]["keywords"] = found_risks
    else:
        summary["risk_assessment"]["summary"] = "✔️ No obvious high-risk keywords detected."

    return summary
