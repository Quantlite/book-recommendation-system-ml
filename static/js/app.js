// ============================================================
// Book Recommendation System - Frontend JS
// Author: Rithish K | 711524BCS143
// ============================================================

// Allow pressing Enter to trigger search
document.getElementById('bookInput').addEventListener('keypress', function(e) {
    if (e.key === 'Enter') getRecommendations();
});

/**
 * Quick-fill a book name and trigger recommendation.
 * Called by the suggestion chips.
 */
function quickSearch(bookName) {
    document.getElementById('bookInput').value = bookName;
    getRecommendations();
}

/**
 * Main function: sends book name to Flask /recommend endpoint,
 * then renders the returned book cards.
 */
async function getRecommendations() {
    const bookName = document.getElementById('bookInput').value.trim();
    const btn = document.getElementById('recommendBtn');
    const errorDiv = document.getElementById('errorMsg');
    const resultsSection = document.getElementById('resultsSection');

    // Validate input
    if (!bookName) {
        showError('Please enter a book title.');
        return;
    }

    // Show loading state
    hideError();
    resultsSection.style.display = 'none';
    btn.disabled = true;
    document.querySelector('.btn-text').style.display = 'none';
    document.querySelector('.btn-loader').style.display = 'inline';

    try {
        // Call Flask API
        const response = await fetch('/recommend', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ book_name: bookName })
        });

        const data = await response.json();

        if (!response.ok || data.error) {
            showError(data.error || 'Something went wrong. Please try again.');
            return;
        }

        // Render results
        renderResults(data);

    } catch (err) {
        showError('Cannot connect to the server. Make sure Flask is running.');
        console.error(err);
    } finally {
        // Reset button
        btn.disabled = false;
        document.querySelector('.btn-text').style.display = 'inline';
        document.querySelector('.btn-loader').style.display = 'none';
    }
}

/**
 * Render recommendation cards from API response.
 * @param {Object} data - { input_book, recommendations: [...] }
 */
function renderResults(data) {
    const section = document.getElementById('resultsSection');
    const grid = document.getElementById('booksGrid');
    const titleSpan = document.getElementById('inputBookTitle');
    const badge = document.getElementById('resultsBadge');

    titleSpan.textContent = `"${data.input_book}"`;
    badge.textContent = `${data.recommendations.length} results`;

    grid.innerHTML = '';

    data.recommendations.forEach((book, index) => {
        const card = document.createElement('div');
        card.className = 'book-card';
        card.style.animationDelay = `${index * 0.08}s`;

        // Star rating display
        const stars = getStarDisplay(book.rating);
        // Similarity as percentage
        const simPercent = Math.round(book.similarity * 100);
        // Genre — show only first 2 genres for cleanliness
        const genres = book.genre.split(' ').slice(0, 3).join(', ');

        card.innerHTML = `
            <div class="book-rank">${index + 1}</div>
            <div class="book-info">
                <div class="book-title">${escapeHtml(book.title)}</div>
                <div class="book-author">by ${escapeHtml(book.author)}</div>
                <div class="book-genre">📖 ${escapeHtml(genres)}</div>
                <div class="book-meta">
                    <span class="meta-tag meta-rating">⭐ ${book.rating} / 5.0</span>
                    <span class="meta-tag meta-similarity">🎯 ${simPercent}% match</span>
                </div>
            </div>
        `;
        grid.appendChild(card);
    });

    section.style.display = 'block';
    section.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/** Convert rating to star string */
function getStarDisplay(rating) {
    const full = Math.floor(rating);
    return '★'.repeat(full) + '☆'.repeat(5 - full);
}

/** Escape HTML to prevent XSS */
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

/** Show error message */
function showError(msg) {
    const errorDiv = document.getElementById('errorMsg');
    errorDiv.textContent = '⚠️ ' + msg;
    errorDiv.style.display = 'block';
}

/** Hide error message */
function hideError() {
    document.getElementById('errorMsg').style.display = 'none';
}
