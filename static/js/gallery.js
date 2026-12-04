/**
 * FaceMatch - Gallery: browse, select and delete photos
 */
(function () {
    'use strict';

    const { confirmDialog, toast } = window.UI;

    const grid = document.getElementById('galleryGrid');
    const selectBtn = document.getElementById('selectBtn');
    const toolbar = document.getElementById('selectionToolbar');
    const selectionLabel = document.getElementById('selectionLabel');
    const deleteBtn = document.getElementById('deleteSelectedBtn');
    const countEl = document.getElementById('galleryCount');
    const emptyState = document.getElementById('emptyState');

    const TRASH = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/></svg>';

    const plural = (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`;
    const photos = () => [...grid.querySelectorAll('.photo:not(.removing)')];

    let selecting = false;

    function formatDate(isoDate) {
        const date = new Date(`${isoDate}T00:00:00`);
        if (isNaN(date)) return isoDate;
        return date.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
    }

    /* ============ Viewer ============ */

    const viewer = new window.Viewer({
        actions: [{
            label: 'Delete',
            icon: TRASH,
            destructive: true,
            onSelect: async (item, v) => {
                const ok = await confirmDialog({
                    title: 'Delete This Photo?',
                    message: 'Its faces will be removed from your library. This can’t be undone.',
                    confirmLabel: 'Delete',
                    destructive: true,
                });
                if (!ok) return;
                const { deleted } = await deletePhotos([item.card]);
                if (deleted.length) v.removeCurrent();
                else toast('The photo couldn’t be deleted.');
            },
        }],
    });

    function viewerItems() {
        return photos().map((card) => {
            const faces = Number(card.dataset.faces);
            return {
                src: `/uploads/${encodeURIComponent(card.dataset.filename)}`,
                el: card.querySelector('img'),
                card,
                caption: `${plural(faces, 'face')} · ${formatDate(card.dataset.date)}`,
            };
        });
    }

    /* ============ Selection ============ */

    function setSelecting(on) {
        selecting = on;
        document.body.classList.toggle('selecting', on);
        selectBtn.textContent = on ? 'Cancel' : 'Select';
        toolbar.classList.toggle('visible', on);
        toolbar.inert = !on;

        photos().forEach((card) => {
            if (on) {
                card.setAttribute('aria-pressed', 'false');
            } else {
                card.removeAttribute('aria-pressed');
                card.classList.remove('selected');
            }
        });
        updateToolbar();
    }

    function toggle(card) {
        const selected = !card.classList.contains('selected');
        card.classList.toggle('selected', selected);
        card.setAttribute('aria-pressed', String(selected));
        updateToolbar();
    }

    function selectedCards() {
        return photos().filter((card) => card.classList.contains('selected'));
    }

    function updateToolbar() {
        const n = selectedCards().length;
        selectionLabel.textContent = n ? `${plural(n, 'Photo')} Selected` : 'Select Photos';
        deleteBtn.disabled = n === 0;
    }

    /* ============ Delete ============ */

    async function deletePhotos(cards) {
        const deleted = [];
        const failed = [];

        for (const card of cards) {
            try {
                const response = await fetch(`/delete/${encodeURIComponent(card.dataset.filename)}`, { method: 'DELETE' });
                const data = await response.json();
                if (data.success) {
                    deleted.push(card);
                    removeCard(card);
                } else {
                    failed.push(card);
                }
            } catch {
                failed.push(card);
            }
        }

        return { deleted, failed };
    }

    function removeCard(card) {
        card.classList.add('removing');
        let removed = false;
        const remove = () => {
            if (removed) return;
            removed = true;
            card.remove();
        };
        card.addEventListener('animationend', remove, { once: true });
        setTimeout(remove, 450); // in case the animation doesn't run
        updateCount();
    }

    function updateCount() {
        const n = photos().length;
        countEl.textContent = plural(n, 'photo');
        if (n === 0) {
            if (selecting) setSelecting(false);
            selectBtn.hidden = true;
            emptyState.hidden = false;
        }
    }

    async function deleteSelected() {
        const cards = selectedCards();
        if (!cards.length) return;

        const ok = await confirmDialog({
            title: cards.length === 1 ? 'Delete This Photo?' : `Delete ${cards.length} Photos?`,
            message: `Their faces will be removed from your library. This can’t be undone.`,
            confirmLabel: 'Delete',
            destructive: true,
        });
        if (!ok) return;

        deleteBtn.disabled = true;
        const { failed } = await deletePhotos(cards);
        if (failed.length) {
            toast(`${plural(failed.length, 'photo')} couldn’t be deleted.`);
            updateToolbar();
        } else {
            setSelecting(false);
        }
    }

    /* ============ Events ============ */

    grid.addEventListener('click', (e) => {
        const card = e.target.closest('.photo');
        if (!card || card.classList.contains('removing')) return;
        if (selecting) {
            toggle(card);
        } else {
            viewer.open(viewerItems(), photos().indexOf(card));
        }
    });

    selectBtn.addEventListener('click', () => setSelecting(!selecting));
    deleteBtn.addEventListener('click', deleteSelected);

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && selecting && !viewer.isOpen && !document.querySelector('.dialog-layer')) {
            setSelecting(false);
        }
    });
})();
