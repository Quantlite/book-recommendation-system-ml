# 📚 Book Recommendation System using Machine Learning

> A content-based book recommendation web app built with Python, scikit-learn, and Flask.
> **Author:** Rithish K | **Register No:** 711524BCS143 | **Course:** AIML

---

## 🌟 Project Overview

This system recommends books similar to any title you enter, using:
- **TF-IDF Vectorization** to convert book features (title, author, genre) into mathematical vectors
- **Cosine Similarity** to measure how similar books are to each other
- **Flask** REST API backend
- **HTML/CSS/JavaScript** frontend

### Sample Output

```
Input: "Harry Potter"
Matched: "Harry Potter and the Philosopher's Stone"

Top 5 Recommendations:
1. Harry Potter and the Chamber of Secrets  (Author: J.K. Rowling | Similarity: 0.92)
2. Harry Potter and the Prisoner of Azkaban (Author: J.K. Rowling | Similarity: 0.89)
3. The Hobbit                               (Author: J.R.R. Tolkien | Similarity: 0.72)
4. The Lord of the Rings                    (Author: J.R.R. Tolkien | Similarity: 0.68)
5. Eragon                                   (Author: Christopher Paolini | Similarity: 0.65)
```

---

## 🗂️ Project Structure

```
book-recommendation-system/
│
├── app.py                  # Flask backend (main entry point)
├── requirements.txt        # Python dependencies
│
├── model/
│   ├── recommend.py        # ML model: TF-IDF + Cosine Similarity
│   ├── books_df.pkl        # (Generated) Preprocessed books dataframe
│   └── cosine_sim.npy      # (Generated) Cosine similarity matrix
│
├── templates/
│   └── index.html          # Main web page
│
├── static/
│   ├── css/
│   │   └── style.css       # App styles
│   └── js/
│       └── app.js          # Frontend JavaScript
│
└── data/                   # (Optional) Place your Goodreads CSV here
    └── books.csv
```

---

## 🛠️ Tech Stack

| Layer     | Technology           |
|-----------|---------------------|
| Language  | Python 3.10+        |
| ML        | scikit-learn, numpy |
| Data      | pandas              |
| Backend   | Flask               |
| Frontend  | HTML, CSS, JS       |
| Dataset   | Goodreads (Kaggle)  |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/book-recommendation-system.git
cd book-recommendation-system
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Add Goodreads dataset
Download `books.csv` from [Kaggle](https://www.kaggle.com/datasets/jealousleopard/goodreads-books) and place it in a `data/` folder. If not added, the built-in sample dataset (50 books) will be used automatically.

### 4. Run the Flask app
```bash
python app.py
```

### 5. Open in browser
```
http://127.0.0.1:5000
```

### 6. (Optional) Train model only
```bash
python model/recommend.py
```

---

## 🔌 API Reference

### `POST /recommend`
Get book recommendations.

**Request:**
```json
{ "book_name": "Harry Potter" }
```

**Response:**
```json
{
  "input_book": "Harry Potter and the Philosopher's Stone",
  "recommendations": [
    {
      "title": "Harry Potter and the Chamber of Secrets",
      "author": "J.K. Rowling",
      "genre": "Fantasy Magic Young Adult",
      "rating": 4.42,
      "similarity": 0.9234
    }
  ]
}
```

### `GET /books`
Returns list of all books in the dataset.

### `GET /health`
System health check.

---

## 🧠 How It Works

```
Book Title Input
      ↓
  TF-IDF Vectorizer (sklearn)
  Converts text → numerical vectors
      ↓
  Cosine Similarity Matrix
  Measures angle between vectors
      ↓
  Top 5 Most Similar Books
      ↓
  Display on Web Interface
```

**Cosine Similarity Formula:**
```
similarity = dot(A, B) / (||A|| × ||B||)
```
Where A and B are TF-IDF vectors of two books.

---

## 📊 Dataset

- **Source:** [Goodreads Books Dataset on Kaggle](https://www.kaggle.com/datasets/jealousleopard/goodreads-books)
- **Key columns used:** `title`, `authors`, `average_rating`, `genres`

---

## 🔮 Future Improvements

- [ ] Add collaborative filtering using user ratings
- [ ] Implement BERT-based semantic embeddings
- [ ] Add user login and reading history
- [ ] Deploy to AWS/Heroku with Docker
- [ ] Add search autocomplete from books list

---

## 📄 License

MIT License — free to use for educational purposes.

---

*Submitted as part of B.E. CSE — Artificial Intelligence and Machine Learning project.*
