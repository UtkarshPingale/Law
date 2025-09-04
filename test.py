import pdfplumber
import pytesseract
from PIL import Image
import PyPDF2

# Path to Tesseract (update if needed)
pytesseract.pytesseract.tesseract_cmd = r"D:\Tesseract-OCR\tesseract.exe"

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts text from a PDF file. Uses PyPDF2 first, then falls back to OCR with Tesseract.
    """
    text = ""

    # --- Try with PyPDF2 (selectable text) ---
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"PyPDF2 extraction failed: {e}")

    # --- Fallback: OCR with pdfplumber ---
    if not text.strip():
        print(f"No text found with PyPDF2. Trying OCR with Tesseract...")
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    pil_img = page.to_image(resolution=300).original
                    ocr_text = pytesseract.image_to_string(pil_img)
                    if ocr_text:
                        text += ocr_text + "\n"
        except Exception as e:
            print(f"OCR extraction failed: {e}")

    return text.strip()

text = extract_text_from_pdf(r"Rent Agreement.pdf")
print(text)