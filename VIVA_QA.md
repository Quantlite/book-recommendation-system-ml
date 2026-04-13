# 🎓 Viva Questions & Answers
## Book Recommendation System — Rithish K (711524BCS143)

---

### Q1. What is a recommendation system?
**A:** A recommendation system is a type of information filtering system that predicts and suggests items a user might be interested in, based on various factors such as their past behaviour, item features, or patterns from similar users. Examples include Netflix (movies), Amazon (products), and Goodreads (books).

---

### Q2. What are the types of recommendation systems?
**A:**
- **Content-Based Filtering:** Recommends items similar to what the user liked before, based on item features (genre, author, description).
- **Collaborative Filtering:** Recommends items liked by other users with similar preferences, without needing item features.
- **Hybrid Systems:** Combines both approaches to improve accuracy and overcome individual limitations.

---

### Q3. What approach does this project use and why?
**A:** This project uses **Content-Based Filtering**. It was chosen because:
- The Goodreads dataset has rich book feature data (title, author, genre).
- No user interaction data (ratings per user) is needed.
- It is simpler and more interpretable for a beginner-level project.

---

### Q4. What is TF-IDF?
**A:** TF-IDF stands for **Term Frequency-Inverse Document Frequency**.
- **TF** = how often a word appears in a document (book's features).
- **IDF** = how rare that word is across all documents (penalises common words like "the").
- **TF-IDF score** = TF × IDF — gives higher weight to words that are unique to a specific book.
- Used to convert text features into numerical vectors for machine learning.

---

### Q5. What is Cosine Similarity?
**A:** Cosine Similarity measures the **cosine of the angle** between two vectors.
- Formula: `cos(θ) = (A · B) / (||A|| × ||B||)`
- Value 1 = identical vectors (very similar books).
- Value 0 = perpendicular vectors (completely different books).
- It is preferred over Euclidean distance for text data because it is not affected by document length.

---

### Q6. Why use Cosine Similarity instead of Euclidean distance?
**A:** Cosine Similarity measures the **direction** of vectors, not their magnitude. For text data, two books about "fantasy magic adventure" will point in the same direction even if one has more words. Euclidean distance would incorrectly penalise longer descriptions.

---

### Q7. What is the shape of the TF-IDF matrix?
**A:** The TF-IDF matrix shape is **(N × V)**, where:
- **N** = number of books in the dataset.
- **V** = size of the vocabulary (unique terms after TF-IDF processing).

For 50 books with a vocabulary of 500 terms, the shape is (50 × 500).

---

### Q8. What is the shape of the cosine similarity matrix?
**A:** The cosine similarity matrix is **(N × N)** — a square matrix where each cell (i, j) holds the similarity score between book i and book j. For 50 books, it is a (50 × 50) matrix.

---

### Q9. What is Flask and why was it used?
**A:** Flask is a lightweight Python web framework used to build REST APIs and web applications. It was chosen because:
- It is simple and beginner-friendly.
- It integrates easily with Python ML models.
- It can serve HTML templates and handle JSON API requests.

---

### Q10. What is the `/recommend` API endpoint?
**A:** It is a `POST` endpoint that:
1. Receives a JSON body: `{ "book_name": "Harry Potter" }`.
2. Calls the `recommend_books()` function in the ML model.
3. Returns a JSON response with the top 5 similar books and their similarity scores.

---

### Q11. How does the frontend communicate with the backend?
**A:** The frontend uses the JavaScript `fetch()` API to send an HTTP `POST` request to the Flask `/recommend` endpoint with the book name as JSON. The response JSON is parsed and rendered as book cards on the page.

---

### Q12. What preprocessing steps were applied to the dataset?
**A:**
1. Drop duplicate book titles.
2. Fill missing values in `genres` and `authors` columns.
3. Combine `title + author + genre` into a single `features` string.
4. Convert to lowercase.
5. Remove punctuation using regex.
6. Apply TF-IDF vectorization.

---

### Q13. What are the limitations of this system?
**A:**
- No personalisation — all users get the same recommendations for the same book.
- Cannot handle new users or items not in the dataset (cold-start problem with collaborative filtering does not apply here, but new books need model retraining).
- TF-IDF does not understand semantic meaning (e.g., "magic" and "sorcery" are treated as different words).
- Quality depends on how well the genre/features data is populated in the dataset.

---

### Q14. How would you improve this system?
**A:**
- Use **BERT or Sentence Transformers** for semantic embeddings to understand meaning beyond keywords.
- Add **Collaborative Filtering** using user ratings to personalise recommendations.
- Implement a **Hybrid model** combining both approaches.
- Add user authentication and a personalised reading history.
- Deploy on cloud using Docker and Kubernetes for scalability.

---

### Q15. What is the cold-start problem?
**A:** The cold-start problem occurs when a system cannot make recommendations because there is insufficient data. For **new users** with no history (user cold-start) or **new books** not in the dataset (item cold-start). Content-based filtering handles the item cold-start better since it only needs item features, not user interaction history.

---

*Good luck with your viva, Rithish!*
