# Job Role Prediction System

A machine learning-powered web application that analyzes resumes and predicts the most suitable job roles using Word2Vec embeddings and Random Forest classification.

## Features

- **Multi-format Support**: Upload resumes in PDF, PNG, JPG, or JPEG formats
- **OCR Integration**: Extracts text from both digital and scanned documents
- **Text Visualization**: Displays extracted resume text for verification
- **ML Predictions**: Uses Word2Vec + Random Forest for accurate job role matching
- **Top 4 Predictions**: Shows the top 4 matching job roles with confidence scores
- **Visual Analytics**:
  - Interactive bar chart for probability visualization
  - Detailed table with progress bars showing match percentages
- **Modern UI**: Clean, responsive design with drag-and-drop file upload

## Prerequisites

Before running the application, you need to have:

1. **Python 3.8 or higher**
2. **Tesseract OCR** installed on your system:
   - Ubuntu/Debian: `sudo apt-get install tesseract-ocr`
   - macOS: `brew install tesseract`
   - Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki

3. **Pre-trained Models** (place in the project root directory):
   - `word2vec_rf_model.model`
   - `random_forest_classifier.pkl`
   - `label_encoder_rf.pkl`

## Installation

1. Clone or download this repository

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure your trained models are in the project directory:
```
project/
├── app.py
├── word2vec_rf_model.model
├── random_forest_classifier.pkl
├── label_encoder_rf.pkl
├── templates/
├── static/
└── uploads/
```

## Running the Application

1. Start the Flask server:
```bash
python app.py
```

2. Open your browser and navigate to:
```
http://localhost:5000
```

3. Upload a resume (PDF or image) and click "Analyze Resume"

4. View the results:
   - Extracted text from the resume
   - Top predicted job role
   - Top 4 predictions with probabilities
   - Visual chart and detailed table

## Project Structure

```
project/
├── app.py                          # Flask backend with ML integration
├── requirements.txt                # Python dependencies
├── README.md                       # Documentation
├── templates/
│   └── index.html                 # Frontend interface
├── static/
│   └── css/
│       └── style.css              # Styling
├── uploads/                        # Temporary file storage
├── word2vec_rf_model.model        # Word2Vec embeddings
├── random_forest_classifier.pkl   # Trained Random Forest model
└── label_encoder_rf.pkl           # Label encoder for job roles
```

## How It Works

1. **File Upload**: User uploads a resume (PDF/image)
2. **Text Extraction**:
   - PDFs: Extracted using pdfplumber
   - Scanned PDFs/Images: OCR using Tesseract
3. **Text Processing**:
   - Tokenization using NLTK
   - Vectorization using trained Word2Vec model
4. **Prediction**: Random Forest classifier predicts job roles
5. **Results Display**: Shows top 4 predictions with confidence scores

## Model Training

The application uses pre-trained models. To train your own models:

1. Prepare a dataset with resume text and job position labels
2. Train Word2Vec on your resume corpus
3. Train Random Forest classifier on Word2Vec embeddings
4. Save models using the provided filenames

Refer to the training scripts in your original code for detailed training procedures.

## API Endpoints

### `GET /`
Returns the main application interface

### `POST /predict`
Accepts resume file and returns predictions

**Request**: Multipart form data with `file` field

**Response**:
```json
{
  "success": true,
  "extracted_text": "Resume text content...",
  "predicted_role": "Data Scientist",
  "top_roles": ["Data Scientist", "ML Engineer", "Data Analyst", "Software Engineer"],
  "top_probabilities": [45.2, 32.1, 15.8, 6.9]
}
```

## Security Considerations

- File size limited to 16MB
- Only accepts PDF and image formats
- Files are deleted after processing
- Uploaded files stored temporarily in `uploads/` directory

## Troubleshooting

**"Failed to load models" error:**
- Ensure all three model files are in the project root directory
- Check file names match exactly

**"Could not extract text" error:**
- Verify Tesseract is installed and accessible
- Check if the PDF/image contains readable text
- Try a different file format

**OCR not working:**
- Install Tesseract OCR on your system
- For Windows, add Tesseract to your PATH

## Technologies Used

- **Backend**: Flask (Python)
- **ML Framework**: scikit-learn, gensim
- **NLP**: NLTK, Word2Vec
- **OCR**: Tesseract, PyMuPDF, pdfplumber
- **Frontend**: HTML5, CSS3, JavaScript
- **Visualization**: Chart.js

## License

This project is for educational and research purposes.
