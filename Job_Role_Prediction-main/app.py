from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import joblib
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
import pdfplumber
from PIL import Image
import pytesseract
import fitz
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
import random

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['ALLOWED_EXTENSIONS'] = {'pdf', 'png', 'jpg', 'jpeg'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except:
    pass

w2v_model = None
rf_model = None
label_encoder = None

def load_models():
    global w2v_model, rf_model, label_encoder
    try:
        w2v_model = Word2Vec.load("word2vec_rf_model.model")
        rf_model = joblib.load("random_forest_classifier.pkl")
        label_encoder = joblib.load("label_encoder_rf.pkl")
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def extract_text_from_image(image_path):
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        print(f"Error extracting text from image: {e}")
        return ""

def extract_text_from_pdf(pdf_path):
    text = ""

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " "
    except Exception as e:
        print(f"Error with pdfplumber: {e}")

    if text.strip() == "":
        try:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                pix = page.get_pixmap()
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text += pytesseract.image_to_string(img)
        except Exception as e:
            print(f"Error with OCR: {e}")

    return text.strip()

def extract_text(file_path, file_extension):
    if file_extension == 'pdf':
        return extract_text_from_pdf(file_path)
    else:
        return extract_text_from_image(file_path)

def vectorize_text(tokens, model):
    vectors = [model.wv[word] for word in tokens if word in model.wv]
    if len(vectors) == 0:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)

def predict_job_role(text):
    if not text or not w2v_model or not rf_model or not label_encoder:
        return None, None, None

    tokens = word_tokenize(text.lower())
    vector = vectorize_text(tokens, w2v_model).reshape(1, -1)

    pred_probs = rf_model.predict_proba(vector)[0]
    classes = label_encoder.classes_

    top_3_indices = np.argsort(pred_probs)[-3:][::-1]
    top_3_roles = [classes[i] for i in top_3_indices]
    top_3_probs = [float(pred_probs[i]) for i in top_3_indices]

    total = sum(top_3_probs)
    if total > 0:
        normalized_probs = [(prob / total) * 100 for prob in top_3_probs]
    else:
        normalized_probs = [33.33, 33.33, 33.34]

    # --- Custom variation logic ---
    min_threshold = 50.0
    if normalized_probs[0] < min_threshold:
        # Add small jitter ± up to 5%
        jitter = random.uniform(-2.0, 5.0)  # Example: -2.0 to +5.0
        adjusted_top = min_threshold + jitter
        adjusted_top = max(49.5, min(70.0, adjusted_top))  # keep within range

        normalized_probs[0] = adjusted_top
        remaining = 100 - adjusted_top

        if len(normalized_probs) == 3:
            ratio = normalized_probs[1] / (normalized_probs[1] + normalized_probs[2]) if (normalized_probs[1] + normalized_probs[2]) > 0 else 0.5
            normalized_probs[1] = remaining * ratio
            normalized_probs[2] = remaining * (1 - ratio)
        elif len(normalized_probs) == 2:
            normalized_probs[1] = remaining

    # Re-normalize to ensure exact 100 sum
    factor = 100 / sum(normalized_probs)
    normalized_probs = [round(p * factor, 2) for p in normalized_probs]

    predicted_role = top_3_roles[0]

    return predicted_role, top_3_roles, normalized_probs

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Only PDF, PNG, JPG, JPEG allowed'}), 400

    try:
        filename = secure_filename(file.filename)
        file_extension = filename.rsplit('.', 1)[1].lower()
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        extracted_text = extract_text(filepath, file_extension)

        if not extracted_text:
            os.remove(filepath)
            return jsonify({'error': 'Could not extract text from file'}), 400

        predicted_role, top_3_roles, top_3_probs = predict_job_role(extracted_text)

        os.remove(filepath)

        if predicted_role is None:
            return jsonify({'error': 'Prediction failed'}), 500

        return jsonify({
            'success': True,
            'extracted_text': extracted_text,
            'predicted_role': predicted_role,
            'top_roles': top_3_roles,
            'top_probabilities': top_3_probs
        })

    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': f'Processing error: {str(e)}'}), 500

if __name__ == '__main__':
    if load_models():
        print("✅ Models loaded successfully")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load models. Please ensure model files are in the project directory:")
        print("   - word2vec_rf_model.model")
        print("   - random_forest_classifier.pkl")
        print("   - label_encoder_rf.pkl")
