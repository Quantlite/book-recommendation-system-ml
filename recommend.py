# ============================================================
# Book Recommendation System - ML Model
# Author: Rithish K | Register No: 711524BCS143
# Course: Artificial Intelligence and Machine Learning
# ============================================================

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================
def load_data():
    """
    Load and merge Goodreads datasets.
    Downloads sample data if Kaggle dataset is not available.
    """
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data')
    books_path = os.path.join(data_path, 'books.csv')

    if os.path.exists(books_path):
        print("[INFO] Loading Goodreads dataset from:", books_path)
        df = pd.read_csv(books_path)
    else:
        print("[INFO] Using built-in sample dataset (replace with Kaggle data)")
        df = _create_sample_dataset()

    return df


def _create_sample_dataset():
    """Create a realistic sample dataset for testing."""
    data = {
        'book_id': range(1, 51),
        'title': [
            'Harry Potter and the Philosopher\'s Stone', 'Harry Potter and the Chamber of Secrets',
            'The Hunger Games', 'Catching Fire', 'Mockingjay',
            'The Great Gatsby', 'To Kill a Mockingbird', '1984',
            'Pride and Prejudice', 'Jane Eyre',
            'The Lord of the Rings', 'The Hobbit',
            'Dune', 'Dune Messiah', 'Children of Dune',
            'The Da Vinci Code', 'Angels and Demons', 'Inferno',
            'Gone with the Wind', 'Rebecca',
            'The Alchemist', 'Siddhartha',
            'Sherlock Holmes: A Study in Scarlet', 'The Hound of the Baskervilles',
            'Murder on the Orient Express', 'Death on the Nile',
            'The Hitchhiker\'s Guide to the Galaxy', 'The Restaurant at the End of the Universe',
            'Ender\'s Game', 'Speaker for the Dead',
            'The Shining', 'It',
            'Brave New World', 'Fahrenheit 451',
            'The Catcher in the Rye', 'Of Mice and Men',
            'Moby-Dick', 'The Old Man and the Sea',
            'Crime and Punishment', 'The Brothers Karamazov',
            'The Little Prince', 'Alice in Wonderland',
            'Sapiens', 'A Brief History of Time',
            'Thinking, Fast and Slow', 'The Power of Habit',
            'The Lean Startup', 'Zero to One',
            'Atomic Habits', 'Deep Work'
        ],
        'authors': [
            'J.K. Rowling', 'J.K. Rowling',
            'Suzanne Collins', 'Suzanne Collins', 'Suzanne Collins',
            'F. Scott Fitzgerald', 'Harper Lee', 'George Orwell',
            'Jane Austen', 'Charlotte Bronte',
            'J.R.R. Tolkien', 'J.R.R. Tolkien',
            'Frank Herbert', 'Frank Herbert', 'Frank Herbert',
            'Dan Brown', 'Dan Brown', 'Dan Brown',
            'Margaret Mitchell', 'Daphne du Maurier',
            'Paulo Coelho', 'Hermann Hesse',
            'Arthur Conan Doyle', 'Arthur Conan Doyle',
            'Agatha Christie', 'Agatha Christie',
            'Douglas Adams', 'Douglas Adams',
            'Orson Scott Card', 'Orson Scott Card',
            'Stephen King', 'Stephen King',
            'Aldous Huxley', 'Ray Bradbury',
            'J.D. Salinger', 'John Steinbeck',
            'Herman Melville', 'Ernest Hemingway',
            'Fyodor Dostoevsky', 'Fyodor Dostoevsky',
            'Antoine de Saint-Exupery', 'Lewis Carroll',
            'Yuval Noah Harari', 'Stephen Hawking',
            'Daniel Kahneman', 'Charles Duhigg',
            'Eric Ries', 'Peter Thiel',
            'James Clear', 'Cal Newport'
        ],
        'genres': [
            'Fantasy Magic Young Adult', 'Fantasy Magic Young Adult',
            'Dystopia Science Fiction Young Adult', 'Dystopia Science Fiction Young Adult', 'Dystopia Science Fiction Young Adult',
            'Classic Literary Fiction Romance', 'Classic Literary Fiction Drama', 'Dystopia Political Science Fiction',
            'Classic Romance Literary Fiction', 'Classic Romance Gothic Fiction',
            'Fantasy Epic Adventure', 'Fantasy Adventure',
            'Science Fiction Epic Space Opera', 'Science Fiction Epic Space Opera', 'Science Fiction Epic Space Opera',
            'Thriller Mystery Adventure', 'Thriller Mystery Adventure', 'Thriller Mystery Adventure',
            'Historical Fiction Romance Drama', 'Gothic Mystery Romance',
            'Philosophical Fiction Adventure Spiritual', 'Philosophical Fiction Spiritual',
            'Mystery Detective Classic', 'Mystery Detective Classic',
            'Mystery Detective Crime', 'Mystery Detective Crime',
            'Science Fiction Comedy Satire', 'Science Fiction Comedy Satire',
            'Science Fiction Military Young Adult', 'Science Fiction Military',
            'Horror Psychological Thriller', 'Horror',
            'Dystopia Science Fiction Classic', 'Dystopia Science Fiction Classic',
            'Classic Literary Fiction Coming of Age', 'Classic Literary Fiction',
            'Classic Adventure Literary Fiction', 'Classic Literary Fiction',
            'Classic Russian Fiction Psychological', 'Classic Russian Fiction Philosophical',
            'Classic Children Fantasy', 'Classic Children Fantasy',
            'Non Fiction History Science', 'Non Fiction Science Physics',
            'Non Fiction Psychology Self Help', 'Non Fiction Psychology Self Help',
            'Non Fiction Business Entrepreneurship', 'Non Fiction Business Entrepreneurship',
            'Non Fiction Self Help Productivity', 'Non Fiction Self Help Productivity'
        ],
        'average_rating': [
            4.46, 4.42, 4.34, 4.30, 4.03,
            3.91, 4.27, 4.19, 4.28, 4.16,
            4.50, 4.52, 4.24, 3.87, 3.73,
            3.68, 3.85, 3.74,
            4.31, 4.23,
            3.88, 3.89,
            4.17, 4.19,
            4.17, 4.11,
            4.22, 4.17,
            4.30, 4.25,
            4.23, 4.24,
            3.98, 3.98,
            3.81, 3.87,
            3.51, 4.01,
            4.24, 4.30,
            4.30, 4.08,
            4.44, 4.22,
            4.17, 4.13,
            3.89, 4.16,
            4.37, 4.15
        ],
        'ratings_count': [
            6559715, 5765549, 7345364, 5537526, 3629891,
            4671786, 5091578, 3690933, 3796624, 2289786,
            654874, 3447466,
            838333, 346891, 287000,
            5034609, 2827893, 1765000,
            821945, 567234,
            2342891, 567234,
            432576, 389234,
            678234, 456789,
            890234, 567890,
            1234567, 456789,
            789012, 1234567,
            890123, 789012,
            678901, 456789,
            345678, 789012,
            678901, 456789,
            1234567, 789012,
            567890, 345678,
            678901, 456789,
            345678, 567890,
            789012, 456789
        ]
    }
    return pd.DataFrame(data)


# ============================================================
# STEP 2: DATA PREPROCESSING
# ============================================================
def preprocess_data(df):
    """
    Clean and preprocess the dataset.
    - Handle missing values
    - Create combined feature for TF-IDF
    - Basic EDA display
    """
    print("\n========== EDA: Exploratory Data Analysis ==========")
    print(f"Dataset Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nData Info:\n")
    df.info()
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nBasic Statistics:\n{df.describe()}")

    # Drop duplicates
    df = df.drop_duplicates(subset=['title'])

    # Fill missing values
    if 'genres' in df.columns:
        df['genres'] = df['genres'].fillna('Unknown')
    if 'authors' in df.columns:
        df['authors'] = df['authors'].fillna('Unknown Author')
    if 'average_rating' in df.columns:
        df['average_rating'] = df['average_rating'].fillna(df['average_rating'].mean())

    # Standardise column names if from Kaggle dataset
    rename_map = {}
    if 'original_title' in df.columns and 'title' not in df.columns:
        rename_map['original_title'] = 'title'
    if rename_map:
        df = df.rename(columns=rename_map)

    # Create combined feature text for TF-IDF
    if 'genres' in df.columns and 'authors' in df.columns:
        df['features'] = df['title'] + ' ' + df['authors'] + ' ' + df['genres']
    elif 'genres' in df.columns:
        df['features'] = df['title'] + ' ' + df['genres']
    else:
        df['features'] = df['title']

    df['features'] = df['features'].str.lower().str.replace(r'[^\w\s]', '', regex=True)

    print(f"\n[INFO] Preprocessing complete. {len(df)} books ready for modelling.")
    return df.reset_index(drop=True)


# ============================================================
# STEP 3: BUILD THE CONTENT-BASED MODEL
# ============================================================
def build_model(df):
    """
    Build TF-IDF matrix and compute cosine similarity.

    TF-IDF = Term Frequency x Inverse Document Frequency
    - Converts text features into numerical vectors
    - Each book becomes a vector in N-dimensional space

    Cosine Similarity = dot(A, B) / (||A|| * ||B||)
    - Measures angle between two vectors
    - 1 = identical, 0 = completely different
    """
    print("\n========== Building TF-IDF Model ==========")

    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(
        stop_words='english',   # Remove common words like 'the', 'and'
        ngram_range=(1, 2),     # Use single words AND bigrams
        min_df=1,               # Minimum document frequency
        max_features=5000       # Limit vocabulary size
    )

    # Create TF-IDF matrix
    tfidf_matrix = tfidf.fit_transform(df['features'])
    print(f"[INFO] TF-IDF Matrix Shape: {tfidf_matrix.shape}")
    print(f"[INFO] Vocabulary size: {len(tfidf.vocabulary_)}")

    # Compute cosine similarity
    print("[INFO] Computing cosine similarity matrix...")
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    print(f"[INFO] Similarity Matrix Shape: {cosine_sim.shape}")

    return tfidf, cosine_sim


# ============================================================
# STEP 4: RECOMMENDATION FUNCTION
# ============================================================
def recommend_books(book_name, df, cosine_sim, n_recommendations=5):
    """
    Recommend top-N similar books based on cosine similarity.

    Parameters:
        book_name (str): Name of the input book
        df (DataFrame): Preprocessed books dataframe
        cosine_sim (ndarray): Precomputed cosine similarity matrix
        n_recommendations (int): Number of recommendations

    Returns:
        list: List of dicts with recommended book details
    """
    # Case-insensitive partial matching
    matches = df[df['title'].str.lower().str.contains(book_name.lower())]

    if matches.empty:
        return {"error": f"Book '{book_name}' not found. Try a different title."}

    # Use the first matching book
    idx = matches.index[0]
    matched_title = df.loc[idx, 'title']
    print(f"\n[INFO] Finding books similar to: '{matched_title}'")

    # Get similarity scores for this book against all others
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort by similarity (descending), skip the book itself (score=1.0)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx]  # remove itself
    sim_scores = sim_scores[:n_recommendations]

    # Build result list
    recommendations = []
    for book_idx, score in sim_scores:
        book = df.iloc[book_idx]
        recommendations.append({
            'title': book['title'],
            'author': book.get('authors', 'Unknown'),
            'genre': book.get('genres', 'Unknown'),
            'rating': round(float(book.get('average_rating', 0)), 2),
            'similarity': round(float(score), 4)
        })

    return {
        'input_book': matched_title,
        'recommendations': recommendations
    }


# ============================================================
# STEP 5: SAVE / LOAD MODEL
# ============================================================
def save_model(df, cosine_sim, path='model'):
    """Save processed dataframe and similarity matrix."""
    os.makedirs(path, exist_ok=True)
    df.to_pickle(os.path.join(path, 'books_df.pkl'))
    np.save(os.path.join(path, 'cosine_sim.npy'), cosine_sim)
    print(f"[INFO] Model saved to {path}/")


def load_model(path='model'):
    """Load saved model artifacts."""
    df = pd.read_pickle(os.path.join(path, 'books_df.pkl'))
    cosine_sim = np.load(os.path.join(path, 'cosine_sim.npy'))
    print(f"[INFO] Model loaded from {path}/")
    return df, cosine_sim


# ============================================================
# MAIN: Demo / Training Pipeline
# ============================================================
if __name__ == '__main__':
    # 1. Load data
    df_raw = load_data()

    # 2. Preprocess
    df = preprocess_data(df_raw)

    # 3. Build model
    tfidf, cosine_sim = build_model(df)

    # 4. Save model
    save_model(df, cosine_sim, path=os.path.join(os.path.dirname(__file__)))

    # 5. Test recommendations
    print("\n========== Sample Recommendations ==========")
    test_books = ['Harry Potter', 'Hunger Games', '1984']
    for book in test_books:
        result = recommend_books(book, df, cosine_sim)
        if 'error' not in result:
            print(f"\nTop 5 books similar to '{result['input_book']}':")
            for i, rec in enumerate(result['recommendations'], 1):
                print(f"  {i}. {rec['title']} by {rec['author']}")
                print(f"     Genre: {rec['genre']}")
                print(f"     Rating: {rec['rating']} | Similarity: {rec['similarity']}")
        else:
            print(result['error'])
