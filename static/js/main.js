/**
 * Face Recognition Service - Main JavaScript
 */

document.addEventListener('DOMContentLoaded', () => {
    // Load stats on page load
    loadStats();

    // Initialize upload functionality
    initUpload();
    initSearch();
});

/**
 * Load database statistics
 */
async function loadStats() {
    try {
        const response = await fetch('/stats');
        const data = await response.json();

        const totalImages = document.getElementById('totalImages');
        const totalFaces = document.getElementById('totalFaces');

        if (totalImages) {
            animateValue(totalImages, 0, data.total_images || 0, 500);
        }
        if (totalFaces) {
            animateValue(totalFaces, 0, data.total_embeddings || 0, 500);
        }
    } catch (error) {
        console.error('Failed to load stats:', error);
    }
}

/**
 * Animate numeric value
 */
function animateValue(element, start, end, duration) {
    const range = end - start;
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);

        const easeOut = 1 - Math.pow(1 - progress, 3);
        const current = Math.floor(start + range * easeOut);

        element.textContent = current;

        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }

    requestAnimationFrame(update);
}

/**
 * Initialize upload functionality
 */
function initUpload() {
    const uploadZone = document.getElementById('uploadZone');
    const uploadInput = document.getElementById('uploadInput');

    if (!uploadZone || !uploadInput) return;

    // Click to upload
    uploadZone.addEventListener('click', () => uploadInput.click());

    // File input change
    uploadInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            uploadFile(e.target.files);  // Pass all files
        }
    });

    // Drag and drop
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');

        if (e.dataTransfer.files.length > 0) {
            uploadFile(e.dataTransfer.files);  // Pass all files
        }
    });
}

/**
 * Upload files to database
 */
async function uploadFile(fileOrFiles) {
    const progressContainer = document.getElementById('uploadProgress');
    const resultMessage = document.getElementById('uploadResult');

    // Handle both single file and FileList
    const files = fileOrFiles instanceof FileList ? Array.from(fileOrFiles) : [fileOrFiles];

    // Validate files
    const validFiles = files.filter(f => isValidImageFile(f));
    if (validFiles.length === 0) {
        showResult(resultMessage, 'error', 'Please upload valid image file(s) (JPG, PNG, WebP)');
        return;
    }

    // Show progress
    progressContainer.style.display = 'block';
    resultMessage.style.display = 'none';
    resultMessage.className = 'result-message';

    try {
        const formData = new FormData();
        validFiles.forEach(file => formData.append('file', file));

        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        progressContainer.style.display = 'none';

        if (data.success) {
            showResult(resultMessage, 'success', data.message);
            loadStats(); // Refresh stats
        } else {
            let errorMsg = data.error || 'Upload failed';
            if (data.details && data.details.length > 0) {
                errorMsg += ': ' + data.details.join(', ');
            }
            showResult(resultMessage, 'error', errorMsg);
        }
    } catch (error) {
        progressContainer.style.display = 'none';
        showResult(resultMessage, 'error', 'Network error: ' + error.message);
    }
}

/**
 * Initialize search functionality
 */
function initSearch() {
    const searchZone = document.getElementById('searchZone');
    const searchInput = document.getElementById('searchInput');

    if (!searchZone || !searchInput) return;

    // Click to search
    searchZone.addEventListener('click', () => searchInput.click());

    // File input change
    searchInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            searchFile(e.target.files[0]);
        }
    });

    // Drag and drop
    searchZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        searchZone.classList.add('dragover');
    });

    searchZone.addEventListener('dragleave', () => {
        searchZone.classList.remove('dragover');
    });

    searchZone.addEventListener('drop', (e) => {
        e.preventDefault();
        searchZone.classList.remove('dragover');

        if (e.dataTransfer.files.length > 0) {
            searchFile(e.dataTransfer.files[0]);
        }
    });
}

/**
 * Search for similar faces
 */
async function searchFile(file) {
    const progressContainer = document.getElementById('searchProgress');
    const resultMessage = document.getElementById('searchResult');
    const resultsSection = document.getElementById('resultsSection');
    const resultsGrid = document.getElementById('resultsGrid');
    const resultsCount = document.getElementById('resultsCount');

    // Validate file
    if (!isValidImageFile(file)) {
        showResult(resultMessage, 'error', 'Please upload a valid image file (JPG, PNG, WebP)');
        return;
    }

    // Show progress
    progressContainer.style.display = 'block';
    resultMessage.style.display = 'none';
    resultMessage.className = 'result-message';
    resultsSection.style.display = 'none';

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch('/search', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        progressContainer.style.display = 'none';

        if (data.success) {
            if (data.matches && data.matches.length > 0) {
                showResult(resultMessage, 'success',
                    `Found ${data.matches.length} match(es) from ${data.query_faces} face(s) in query image`);

                // Display results
                resultsGrid.innerHTML = '';
                data.matches.forEach((match, index) => {
                    const card = createResultCard(match, index);
                    resultsGrid.appendChild(card);
                });

                resultsCount.textContent = `${data.matches.length} match(es)`;
                resultsSection.style.display = 'block';
            } else {
                showResult(resultMessage, 'error', 'No matching faces found in database');
                resultsSection.style.display = 'none';
            }
        } else {
            showResult(resultMessage, 'error', data.error || 'Search failed');
            resultsSection.style.display = 'none';
        }
    } catch (error) {
        progressContainer.style.display = 'none';
        showResult(resultMessage, 'error', 'Network error: ' + error.message);
    }
}

/**
 * Create a result card element
 */
function createResultCard(match, index) {
    const card = document.createElement('div');
    card.className = 'result-card';
    card.style.animationDelay = `${index * 0.05}s`;

    const similarity = (match.similarity * 100).toFixed(1);

    card.innerHTML = `
        <img src="/thumbnail/${match.image_filename}" 
             alt="Match ${index + 1}" 
             class="result-image"
             loading="lazy"
             onclick="openImageModal('${match.image_filename}', '${similarity}')">
        <div class="result-info">
            <div class="similarity-score">
                <div class="similarity-bar">
                    <div class="similarity-fill" style="width: ${similarity}%"></div>
                </div>
                <span class="similarity-value">${similarity}%</span>
            </div>
        </div>
    `;

    return card;
}

/**
 * Validate image file
 */
function isValidImageFile(file) {
    const validTypes = ['image/jpeg', 'image/png', 'image/gif', 'image/webp', 'image/bmp'];
    return validTypes.includes(file.type);
}

/**
 * Show result message
 */
function showResult(element, type, message) {
    element.textContent = message;
    element.className = `result-message ${type}`;
    element.style.display = 'block';
}
