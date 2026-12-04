/**
 * FaceMatch - Search page: add photos and search for faces
 */
(function () {
    'use strict';

    const { reducedMotion } = window.UI;
    const viewer = new window.Viewer();

    const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/gif', 'image/webp', 'image/bmp'];
    const FORMATS = 'JPG, PNG, WebP, GIF or BMP';

    const $ = (id) => document.getElementById(id);
    const plural = (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`;

    /* ============ Stats ============ */

    async function loadStats() {
        try {
            const response = await fetch('/stats');
            const data = await response.json();
            countTo($('totalImages'), data.total_images || 0);
            countTo($('totalFaces'), data.total_embeddings || 0);
        } catch (error) {
            console.error('Failed to load stats:', error);
        }
    }

    /** Count from the value on screen to the new one. */
    function countTo(el, end) {
        if (!el) return;
        const start = parseInt(el.textContent, 10) || 0;
        if (reducedMotion() || start === end) {
            el.textContent = end;
            return;
        }
        const duration = 500;
        const t0 = performance.now();
        const step = (now) => {
            const p = Math.min((now - t0) / duration, 1);
            const eased = 1 - Math.pow(1 - p, 3);
            el.textContent = Math.round(start + (end - start) * eased);
            if (p < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    }

    /* ============ Drop zones ============ */

    function setupDropZone(zone, input, onFiles) {
        zone.addEventListener('click', () => input.click());
        zone.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                input.click();
            }
        });

        input.addEventListener('change', () => {
            if (input.files.length) onFiles([...input.files]);
            input.value = ''; // allow choosing the same file again
        });

        // Count enter/leave pairs so moving over child elements doesn't flicker
        let depth = 0;
        zone.addEventListener('dragenter', (e) => {
            e.preventDefault();
            depth++;
            zone.classList.add('dragover');
        });
        zone.addEventListener('dragover', (e) => {
            e.preventDefault();
            e.dataTransfer.dropEffect = 'copy';
        });
        zone.addEventListener('dragleave', () => {
            depth = Math.max(0, depth - 1);
            if (depth === 0) zone.classList.remove('dragover');
        });
        zone.addEventListener('drop', (e) => {
            e.preventDefault();
            depth = 0;
            zone.classList.remove('dragover');
            const files = [...e.dataTransfer.files];
            if (files.length) onFiles(files);
        });
    }

    // A photo dropped next to a zone shouldn't navigate away from the page
    window.addEventListener('dragover', (e) => e.preventDefault());
    window.addEventListener('drop', (e) => e.preventDefault());

    function setBusy(zone, busy) {
        zone.classList.toggle('busy', busy);
        zone.setAttribute('aria-busy', String(busy));
    }

    /* ============ Status messages ============ */

    function showStatus(el, type, message, details) {
        el.className = `status ${type}`;
        el.textContent = '';
        const body = document.createElement('div');
        body.textContent = message;
        if (details) {
            const detail = document.createElement('span');
            detail.className = 'status-detail';
            detail.textContent = details;
            body.appendChild(detail);
        }
        el.appendChild(body);
        el.hidden = false;
    }

    function hideStatus(el) {
        el.hidden = true;
    }

    async function readJson(response) {
        try {
            return await response.json();
        } catch {
            return { success: false, error: `The server responded with an error (${response.status}).` };
        }
    }

    /** "photo.jpg: No faces detected" -> "photo.jpg (no faces found)" */
    function describeSkipped(details) {
        if (!details || !details.length) return '';
        return 'Skipped: ' + details.map((d) => {
            const i = d.lastIndexOf(': ');
            if (i < 0) return d;
            const reason = d.slice(i + 2) === 'No faces detected' ? 'no faces found' : d.slice(i + 2).toLowerCase();
            return `${d.slice(0, i)} (${reason})`;
        }).join(', ');
    }

    /* ============ Add photos ============ */

    async function uploadFiles(files) {
        const zone = $('uploadZone');
        const status = $('uploadResult');
        const valid = files.filter((f) => ALLOWED_TYPES.includes(f.type));

        if (!valid.length) {
            showStatus(status, 'error', `Choose ${FORMATS} images.`);
            return;
        }

        hideStatus(status);
        setBusy(zone, true);

        try {
            const formData = new FormData();
            valid.forEach((file) => formData.append('file', file));

            const response = await fetch('/upload', { method: 'POST', body: formData });
            const data = await readJson(response);

            if (data.success) {
                const added = data.files ? data.files.length : valid.length;
                showStatus(status, 'success',
                    `Added ${plural(added, 'photo')} with ${plural(data.total_faces, 'face')}.`,
                    describeSkipped(data.errors));
                loadStats();
            } else {
                const allNoFaces = data.details && data.details.every((d) => d.endsWith('No faces detected'));
                const message = allNoFaces
                    ? (valid.length === 1 ? 'No faces were found in this photo.' : 'No faces were found in these photos.')
                    : (data.error || 'The photos couldn’t be added.');
                showStatus(status, 'error', message, allNoFaces ? '' : describeSkipped(data.details));
            }
        } catch (error) {
            showStatus(status, 'error', 'Couldn’t reach the server.', error.message);
        } finally {
            setBusy(zone, false);
        }
    }

    /* ============ Search ============ */

    async function searchFile(file) {
        const zone = $('searchZone');
        const status = $('searchResult');
        const section = $('resultsSection');

        if (!ALLOWED_TYPES.includes(file.type)) {
            showStatus(status, 'error', `Choose a ${FORMATS} image.`);
            return;
        }

        hideStatus(status);
        setBusy(zone, true);

        try {
            const formData = new FormData();
            formData.append('file', file);

            const response = await fetch('/search', { method: 'POST', body: formData });
            const data = await readJson(response);

            if (!data.success) {
                const message = data.error === 'No faces detected in query image'
                    ? 'No face was found in this photo. Try one where the face is clear and facing the camera.'
                    : (data.error || 'The search didn’t work.');
                showStatus(status, 'error', message);
                section.hidden = true;
                return;
            }

            const matches = data.matches || [];
            if (!matches.length) {
                showStatus(status, 'info', 'No matches in your library.',
                    data.query_faces > 1 ? `Searched for ${data.query_faces} faces.` : '');
                section.hidden = true;
                return;
            }

            showStatus(status, 'success', `Found ${plural(matches.length, 'match', 'matches')}.`,
                data.query_faces > 1 ? `Searched for ${data.query_faces} faces in your photo.` : '');
            renderResults(matches);
            section.hidden = false;
            section.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'start' });
        } catch (error) {
            showStatus(status, 'error', 'Couldn’t reach the server.', error.message);
        } finally {
            setBusy(zone, false);
        }
    }

    function renderResults(matches) {
        const grid = $('resultsGrid');
        grid.textContent = '';
        $('resultsCount').textContent = plural(matches.length, 'match', 'matches');

        const items = [];
        matches.forEach((match, i) => {
            const percent = Math.round(match.similarity * 100);
            const filename = encodeURIComponent(match.image_filename);

            const card = document.createElement('button');
            card.type = 'button';
            card.className = 'photo pressable appear';
            card.style.setProperty('--delay', `${Math.min(i * 40, 400)}ms`);
            card.setAttribute('aria-label', `Match, ${percent}% similar`);

            const img = document.createElement('img');
            img.src = `/thumbnail/${filename}`;
            img.alt = '';
            img.loading = 'lazy';
            img.draggable = false;

            const badge = document.createElement('span');
            badge.className = 'badge' + (match.similarity >= 0.5 ? ' strong' : '');
            badge.setAttribute('aria-hidden', 'true');
            badge.textContent = `${percent}%`;

            card.append(img, badge);
            // Once it has arrived, the card shouldn't replay its entrance
            card.addEventListener('animationend', () => card.classList.remove('appear'), { once: true });
            card.addEventListener('click', () => viewer.open(items, i));
            grid.appendChild(card);

            items.push({ src: `/uploads/${filename}`, el: img, caption: `${percent}% similar` });
        });
    }

    /* ============ Init ============ */

    loadStats();
    setupDropZone($('uploadZone'), $('uploadInput'), uploadFiles);
    setupDropZone($('searchZone'), $('searchInput'), (files) => searchFile(files[0]));
})();
