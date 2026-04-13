# ============================================================
# Book Recommendation System - Flask Backend
# Author: Rithish K | Register No: 711524BCS143
# Course: Artificial Intelligence and Machine Learning
# ============================================================

from flask import Flask, request, jsonify, render_template
import os
import sys

# Add model directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'model'))
from recommend import load_data, preprocess_data, build_model, recommend_books, save_model, load_model

app = Flask(__name__)

# ============================================================
# Load or build model at startup
# ============================================================
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model')
DF_PATH = os.path.join(MODEL_PATH, 'books_df.pkl')
SIM_PATH = os.path.join(MODEL_PATH, 'cosine_sim.npy')

print("[INFO] Initialising Book Recommendation System...")

if os.path.exists(DF_PATH) and os.path.exists(SIM_PATH):
    # Load pre-built model
    books_df, cosine_sim = load_model(MODEL_PATH)
else:
    # Build model fresh
    print("[INFO] Pre-built model not found. Building model...")
    df_raw = load_data()
    books_df = preprocess_data(df_raw)
    _, cosine_sim = build_model(books_df)
    save_model(books_df, cosine_sim, MODEL_PATH)

print(f"[INFO] System ready with {len(books_df)} books loaded.")


# ============================================================
# ROUTES
# ============================================================

@app.route('/')
def index():
    """Serve the main web page."""
    return render_template('index.html')


@app.route('/recommend', methods=['POST'])
def recommend():
    """
    API endpoint to get book recommendations.

    Request body (JSON):
        { "book_name": "Harry Potter" }

    Response (JSON):
        {
            "input_book": "Harry Potter and the Philosopher's Stone",
            "recommendations": [
                {
                    "title": "...",
                    "author": "...",
                    "genre": "...",
                    "rating": 4.4,
                    "similarity": 0.85
                },
                ...
            ]
        }
    """
    try:
        data = request.get_json()

        if not data or 'book_name' not in data:
            return jsonify({'error': 'Please provide a book_name in the request body.'}), 400

        book_name = data['book_name'].strip()
        if not book_name:
            return jsonify({'error': 'Book name cannot be empty.'}), 400

        result = recommend_books(book_name, books_df, cosine_sim, n_recommendations=5)
        return jsonify(result), 200

    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/books', methods=['GET'])
def get_books():
    """Return list of all available books (for autocomplete)."""
    titles = books_df['title'].tolist()
    return jsonify({'books': titles, 'count': len(titles)}), 200


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'books_loaded': len(books_df),
        'model': 'TF-IDF + Cosine Similarity'
    }), 200


# ============================================================
# RUN
# ============================================================
if __name__ == '__main__':
    print("\n" + "="*50)
    print("  Book Recommendation System")
    print("  Author: Rithish K | 711524BCS143")
    print("  Open: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
