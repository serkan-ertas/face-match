/**
 * FaceMatch - photo viewer
 *
 * - Opens from the tapped thumbnail and closes back into it (spatial consistency)
 * - Horizontal drag pages between photos, 1:1 with the finger; release projects the
 *   flick's momentum to pick the page, and the spring inherits the release velocity
 * - Rubber-bands past the first and last photo
 * - Vertical drag shrinks the photo and dims the backdrop; release dismisses or
 *   springs back depending on where the gesture was heading
 * - Every animation can be grabbed mid-flight and redirected
 *
 * Usage:
 *   const viewer = new Viewer({ actions: [{ label, icon, destructive, onSelect(item, viewer) }] });
 *   viewer.open([{ src, el, caption, alt }], index);
 *   - src:     full-size image URL
 *   - el:      thumbnail <img> on the page (open/close animate from/to it)
 */
(function () {
    'use strict';

    const { Spring, VelocityTracker, project, rubberband, reducedMotion } = window.UI;

    const PAGE_GAP = 24;
    const SLOP = 10;                  // px of movement before a drag commits to an axis
    const DISMISS_DISTANCE = 110;     // projected px needed to dismiss

    const MOVE = { dampingRatio: 1, response: 0.4 };
    const SETTLE = { dampingRatio: 1, response: 0.35 };

    const ICONS = {
        close: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>',
        prev: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 5l-7 7 7 7"/></svg>',
        next: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 5l7 7-7 7"/></svg>',
    };

    const clamp = (v, min, max) => Math.min(max, Math.max(min, v));

    class Viewer {
        constructor({ actions = [] } = {}) {
            this.actions = actions;
            this.items = [];
            this.slides = [];
            this.index = 0;
            this.isOpen = false;
            this.closing = false;
            this.fadeMedia = false;
            this.cropFrom = { x: 0, y: 0, r: 4 };
            this.pointerId = null;
            this.drag = null;
            this.tracker = new VelocityTracker();

            this._build();

            const renderMedia = () => this._renderMedia();
            const maybeFinish = () => this._maybeFinish();

            this.track = new Spring(0, {
                restDelta: 0.5,
                onUpdate: (v) => { this.trackEl.style.transform = `translate3d(${v}px, 0, 0)`; },
            });
            // X and Y are independent springs so diagonal flicks stay in sync
            this.x = new Spring(0, { restDelta: 0.5, onUpdate: renderMedia, onRest: maybeFinish });
            this.y = new Spring(0, { restDelta: 0.5, onUpdate: renderMedia, onRest: maybeFinish });
            this.scale = new Spring(1, { restDelta: 0.001, onUpdate: renderMedia, onRest: maybeFinish });
            this.crop = new Spring(0, { restDelta: 0.001, onUpdate: renderMedia, onRest: maybeFinish });
            this.fade = new Spring(0, { restDelta: 0.004, onUpdate: () => this._renderFade(), onRest: maybeFinish });

            this._onKey = this._onKey.bind(this);
            this._onResize = this._onResize.bind(this);

            this.el.addEventListener('pointerdown', (e) => this._onDown(e));
            this.el.addEventListener('pointermove', (e) => this._onMove(e));
            this.el.addEventListener('pointerup', (e) => this._onUp(e));
            this.el.addEventListener('pointercancel', (e) => this._onUp(e));
        }

        get current() {
            return this.items[this.index];
        }

        /* ============ DOM ============ */

        _build() {
            const el = document.createElement('div');
            el.className = 'viewer';
            el.hidden = true;
            el.setAttribute('role', 'dialog');
            el.setAttribute('aria-modal', 'true');
            el.setAttribute('aria-label', 'Photo viewer');
            el.innerHTML = `
                <div class="viewer-backdrop"></div>
                <div class="viewer-track"></div>
                <div class="viewer-chrome viewer-top">
                    <span class="viewer-counter" aria-live="polite"></span>
                    <div class="viewer-actions"></div>
                </div>
                <button type="button" class="icon-btn viewer-arrow viewer-prev pressable" aria-label="Previous photo">${ICONS.prev}</button>
                <button type="button" class="icon-btn viewer-arrow viewer-next pressable" aria-label="Next photo">${ICONS.next}</button>
                <div class="viewer-chrome viewer-bottom">
                    <span class="viewer-caption"></span>
                </div>`;

            this.el = el;
            this.backdrop = el.querySelector('.viewer-backdrop');
            this.trackEl = el.querySelector('.viewer-track');
            this.counter = el.querySelector('.viewer-counter');
            this.caption = el.querySelector('.viewer-caption');
            this.prevBtn = el.querySelector('.viewer-prev');
            this.nextBtn = el.querySelector('.viewer-next');

            const actionsEl = el.querySelector('.viewer-actions');
            for (const action of this.actions) {
                const btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'icon-btn pressable' + (action.destructive ? ' destructive' : '');
                btn.setAttribute('aria-label', action.label);
                btn.title = action.label;
                btn.innerHTML = action.icon;
                btn.addEventListener('click', () => action.onSelect(this.current, this));
                actionsEl.appendChild(btn);
            }

            this.closeBtn = document.createElement('button');
            this.closeBtn.type = 'button';
            this.closeBtn.className = 'icon-btn pressable';
            this.closeBtn.setAttribute('aria-label', 'Close');
            this.closeBtn.title = 'Close';
            this.closeBtn.innerHTML = ICONS.close;
            this.closeBtn.addEventListener('click', () => this.close());
            actionsEl.appendChild(this.closeBtn);

            this.prevBtn.addEventListener('click', () => this.go(this.index - 1));
            this.nextBtn.addEventListener('click', () => this.go(this.index + 1));

            document.body.appendChild(el);
        }

        _layout() {
            this.pageWidth = window.innerWidth + PAGE_GAP;
        }

        _fitSize(aspect) {
            const coarse = window.matchMedia('(pointer: coarse)').matches;
            // Leave room for the arrows and chrome on desktop; go edge to edge on touch
            const maxW = window.innerWidth - (coarse ? 0 : 2 * 76);
            const maxH = window.innerHeight - (coarse ? 0 : 2 * 64);
            let w = maxW;
            let h = w / aspect;
            if (h > maxH) {
                h = maxH;
                w = h * aspect;
            }
            return { w, h };
        }

        _buildSlides() {
            this.trackEl.textContent = '';
            this.slides = this.items.map((item, i) => {
                const slide = document.createElement('div');
                slide.className = 'viewer-slide';
                slide.style.transform = `translate3d(${i * this.pageWidth}px, 0, 0)`;
                const media = document.createElement('div');
                media.className = 'viewer-media';
                slide.appendChild(media);
                this.trackEl.appendChild(slide);
                return { slide, media, img: null, aspect: 1, w: 0, h: 0 };
            });
        }

        /** Load a slide lazily: the cached thumbnail shows instantly, the full image replaces it. */
        _ensureSlide(i) {
            const s = this.slides[i];
            if (!s || s.img) return;
            const item = this.items[i];

            const img = document.createElement('img');
            img.alt = item.alt || '';
            img.decoding = 'async';
            img.draggable = false;

            const thumb = item.el;
            if (thumb && thumb.complete && thumb.naturalWidth) {
                s.aspect = thumb.naturalWidth / thumb.naturalHeight;
                img.src = thumb.currentSrc || thumb.src;
            }
            s.media.appendChild(img);
            s.img = img;
            this._sizeSlide(i);

            const full = new Image();
            full.decoding = 'async';
            full.onload = () => {
                s.aspect = full.naturalWidth / full.naturalHeight;
                img.src = full.src;
                this._sizeSlide(i);
            };
            full.src = item.src;
        }

        _ensureNear() {
            for (let i = this.index - 1; i <= this.index + 1; i++) this._ensureSlide(i);
        }

        _sizeSlide(i) {
            const s = this.slides[i];
            const { w, h } = this._fitSize(s.aspect);
            s.w = w;
            s.h = h;
            s.media.style.width = `${w}px`;
            s.media.style.height = `${h}px`;
        }

        /* ============ Rendering ============ */

        _renderMedia() {
            const s = this.slides[this.index];
            if (!s) return;
            s.media.style.transform =
                `translate3d(${this.x.value}px, ${this.y.value}px, 0) scale(${this.scale.value})`;

            // Crop morphs between the square thumbnail and the full photo
            const c = clamp(this.crop.value, 0, 1);
            if (c > 0.001) {
                const ix = c * this.cropFrom.x;
                const iy = c * this.cropFrom.y;
                const r = 4 + c * (this.cropFrom.r - 4);
                s.media.style.clipPath = `inset(${iy}px ${ix}px round ${r}px)`;
            } else {
                s.media.style.clipPath = '';
            }

            s.media.style.opacity = this.fadeMedia ? clamp(this.fade.value, 0, 1) : '';
        }

        _renderFade() {
            const v = clamp(this.fade.value, 0, 1);
            this.backdrop.style.opacity = v;
            const chrome = v * v;
            this.el.querySelectorAll('.viewer-chrome, .viewer-arrow').forEach((n) => { n.style.opacity = chrome; });
            if (this.fadeMedia) this._renderMedia();
        }

        _updateChrome() {
            const n = this.items.length;
            this.counter.textContent = n > 1 ? `${this.index + 1} of ${n}` : '';
            this.counter.style.visibility = n > 1 ? '' : 'hidden';
            this.caption.textContent = (this.current && this.current.caption) || '';
            this.prevBtn.disabled = this.index === 0;
            this.nextBtn.disabled = this.index >= n - 1;
        }

        /* ============ Source thumbnail ============ */

        _sourceBox(i) {
            const item = this.items[i];
            const el = item && item.el;
            return el ? (el.closest('.photo') || el) : null;
        }

        _hideSource() {
            this._showSource();
            const box = this._sourceBox(this.index);
            if (box) {
                box.style.visibility = 'hidden';
                this.hiddenEl = box;
            }
        }

        _showSource() {
            if (this.hiddenEl) this.hiddenEl.style.visibility = '';
            this.hiddenEl = null;
        }

        /** Transform that places the current photo exactly over its thumbnail. */
        _sourceTransform(i) {
            const box = this._sourceBox(i);
            const s = this.slides[i];
            if (!box || !box.isConnected || !s || !s.w) return null;

            const r = box.getBoundingClientRect();
            const onScreen = r.width > 0 && r.bottom > 0 && r.top < window.innerHeight &&
                r.right > 0 && r.left < window.innerWidth;
            if (!onScreen) return null;

            // Scale so the photo covers the thumbnail, then crop it back to the thumbnail's shape
            const scale = Math.max(r.width / s.w, r.height / s.h);
            const radius = parseFloat(getComputedStyle(box).borderTopLeftRadius) || 0;
            return {
                x: r.left + r.width / 2 - window.innerWidth / 2,
                y: r.top + r.height / 2 - window.innerHeight / 2,
                scale,
                crop: {
                    x: Math.max(0, (s.w - r.width / scale) / 2),
                    y: Math.max(0, (s.h - r.height / scale) / 2),
                    r: radius / scale,
                },
            };
        }

        /* ============ Open / close ============ */

        open(items, index = 0) {
            if (!items.length) return;
            if (this.isOpen) this._finishClose();

            this.items = items.slice();
            this.index = clamp(index, 0, items.length - 1);
            this.isOpen = true;
            this.closing = false;
            this.fadeMedia = false;
            this.previousFocus = document.activeElement;

            this._layout();
            this._buildSlides();
            this.el.hidden = false;
            this.el.classList.remove('chrome-hidden');
            document.documentElement.style.overflow = 'hidden';

            this.track.set(-this.index * this.pageWidth);
            this._ensureNear();
            this._updateChrome();

            const from = reducedMotion() ? null : this._sourceTransform(this.index);
            this._hideSource();

            if (from) {
                this.cropFrom = from.crop;
                this.x.set(from.x);
                this.y.set(from.y);
                this.scale.set(from.scale);
                this.crop.set(1);
            } else {
                // No thumbnail to grow from: materialize in place
                this.fadeMedia = true;
                this.x.set(0);
                this.y.set(0);
                this.scale.set(reducedMotion() ? 1 : 0.94);
                this.crop.set(0);
            }
            this.fade.set(0);

            this.x.to(0, MOVE);
            this.y.to(0, MOVE);
            this.scale.to(1, MOVE);
            this.crop.to(0, MOVE);
            this.fade.to(1, SETTLE);

            document.addEventListener('keydown', this._onKey);
            window.addEventListener('resize', this._onResize);
            this.closeBtn.focus({ preventScroll: true });
        }

        /** Close back into the thumbnail, continuing at the gesture's velocity. */
        close(velocity = { x: 0, y: 0 }) {
            if (!this.isOpen || this.closing) return;
            this.closing = true;

            const to = reducedMotion() ? null : this._sourceTransform(this.index);
            if (to) {
                this.cropFrom = to.crop;
                this.x.to(to.x, { ...MOVE, velocity: velocity.x });
                this.y.to(to.y, { ...MOVE, velocity: velocity.y });
                this.scale.to(to.scale, MOVE);
                this.crop.to(1, MOVE);
            } else {
                // Thumbnail is off screen: drift along the gesture and fade out
                this.fadeMedia = true;
                const drift = reducedMotion() ? 0 : Math.sign(velocity.y || 1) * 40;
                this.x.to(this.x.value, { ...MOVE, velocity: velocity.x });
                this.y.to(this.y.value + drift, { ...MOVE, velocity: velocity.y });
                this.scale.to(reducedMotion() ? this.scale.value : this.scale.value * 0.94, MOVE);
                this.crop.to(0, MOVE);
            }
            this.fade.to(0, SETTLE);
        }

        _maybeFinish() {
            if (!this.closing) return;
            const moving = [this.x, this.y, this.scale, this.crop, this.fade].some((s) => s.animating);
            if (!moving) this._finishClose();
        }

        _finishClose() {
            [this.x, this.y, this.scale, this.crop, this.fade, this.track].forEach((s) => s.stop());
            this.closing = false;
            this.isOpen = false;
            this.pointerId = null;
            this.drag = null;
            this.el.hidden = true;
            this._showSource();
            this.trackEl.textContent = '';
            this.slides = [];
            document.documentElement.style.overflow = '';
            document.removeEventListener('keydown', this._onKey);
            window.removeEventListener('resize', this._onResize);
            if (this.previousFocus && this.previousFocus.isConnected) {
                this.previousFocus.focus({ preventScroll: true });
            }
        }

        /* ============ Paging ============ */

        _setIndex(i) {
            if (i === this.index) return;
            const old = this.slides[this.index];
            if (old) {
                old.media.style.transform = '';
                old.media.style.clipPath = '';
                old.media.style.opacity = '';
            }
            this.index = i;
            this.fadeMedia = false;
            this.x.set(0);
            this.y.set(0);
            this.scale.set(1);
            this.crop.set(0);
            this._ensureNear();
            this._updateChrome();
            this._hideSource();
        }

        /** Go to a photo (keyboard and arrow buttons). */
        go(i) {
            if (!this.isOpen || this.closing) return;
            const n = this.items.length;
            if (i < 0 || i >= n) {
                // Nothing more here: a small push against the edge that settles back
                if (!reducedMotion()) {
                    const dir = i < 0 ? 1 : -1;
                    this.track.to(-this.index * this.pageWidth, { dampingRatio: 0.7, response: 0.3, velocity: dir * 500 });
                }
                return;
            }
            this._setIndex(i);
            const target = -i * this.pageWidth;
            if (reducedMotion()) {
                this.track.set(target);
                this.slides[i].media.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 200, easing: 'ease-out' });
            } else {
                this.track.to(target, SETTLE);
            }
        }

        /** Remove the current photo (after it was deleted) and show its neighbour. */
        removeCurrent() {
            if (!this.isOpen) return;
            this.items.splice(this.index, 1);
            this.hiddenEl = null;

            if (!this.items.length) {
                this.closing = true;
                this.fadeMedia = true;
                this.scale.to(reducedMotion() ? 1 : 0.9, MOVE);
                this.fade.to(0, SETTLE);
                return;
            }

            this.index = Math.min(this.index, this.items.length - 1);
            this._buildSlides();
            this.track.set(-this.index * this.pageWidth);
            this._ensureNear();
            this._updateChrome();
            this._hideSource();

            this.fadeMedia = false;
            this.x.set(0);
            this.y.set(0);
            this.crop.set(0);
            this.scale.set(reducedMotion() ? 1 : 0.92);
            this.scale.to(1, SETTLE);
            this.slides[this.index].media.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 250, easing: 'ease-out' });
        }

        /* ============ Gestures ============ */

        _onDown(e) {
            if (!this.isOpen || e.button !== 0 || this.pointerId !== null) return;
            if (e.target.closest('button')) return;

            this.pointerId = e.pointerId;
            try {
                // Keep tracking even when the pointer leaves the window
                this.el.setPointerCapture(e.pointerId);
            } catch {
                /* pointer already gone: tracking still works while inside */
            }

            // Grab: freeze everything at its on-screen value and take over from there
            this.closing = false;
            [this.x, this.y, this.scale, this.crop, this.fade, this.track].forEach((s) => s.stop());
            if (this.fadeMedia) {
                this.fadeMedia = false;
                this._renderMedia();
            }

            this.drag = {
                startX: e.clientX,
                startY: e.clientY,
                axis: null,
                track: this.track.value,
                x: this.x.value,
                y: this.y.value,
                scale: this.scale.value,
                fade: this.fade.value,
            };
            this.tracker.reset();
            this.tracker.add(e.clientX, e.clientY);
        }

        _onMove(e) {
            if (e.pointerId !== this.pointerId || !this.drag) return;
            const d = this.drag;
            this.tracker.add(e.clientX, e.clientY);

            const dx = e.clientX - d.startX;
            const dy = e.clientY - d.startY;

            if (!d.axis) {
                // Wait for clear intent, then track the full distance from where the finger landed
                if (Math.hypot(dx, dy) < SLOP) return;
                d.axis = Math.abs(dx) > Math.abs(dy) ? 'x' : 'y';
            }

            if (d.axis === 'x') {
                const min = -(this.items.length - 1) * this.pageWidth;
                const max = 0;
                let t = d.track + dx;
                if (t > max) t = max + rubberband(t - max, window.innerWidth);
                else if (t < min) t = min + rubberband(t - min, window.innerWidth);
                this.track.set(t);
            } else {
                // Shrink and dim as the photo is pulled away: the motion hints at the outcome.
                // Relative to the grab point, so grabbing mid-animation doesn't jump.
                const progress = this._pullProgress(d.y + dy);
                const shrink = (1 - 0.3 * progress) / (1 - 0.3 * this._pullProgress(d.y));
                this.x.set(d.x + dx);
                this.y.set(d.y + dy);
                this.scale.set(d.scale * shrink);
                this.fade.set(Math.min(d.fade, 1 - progress));
            }
        }

        _onUp(e) {
            if (e.pointerId !== this.pointerId || !this.drag) return;
            this.pointerId = null;
            const d = this.drag;
            this.drag = null;
            const cancelled = e.type === 'pointercancel';
            const v = cancelled ? { x: 0, y: 0 } : this.tracker.get();

            if (!d.axis) {
                if (!cancelled) {
                    if (this._hitMedia(e.clientX, e.clientY)) {
                        // Tap on the photo: show or hide the controls
                        this.el.classList.toggle('chrome-hidden');
                    } else {
                        this.close();
                        return;
                    }
                }
                this._settleMedia();
                return;
            }

            if (d.axis === 'x') {
                // Pick the page nearest to where the flick is heading, not where it was released
                const projected = this.track.value + project(v.x);
                let page = Math.round(-projected / this.pageWidth);
                page = clamp(page, this.index - 1, this.index + 1);
                page = clamp(page, 0, this.items.length - 1);
                this._setIndex(page);
                this.track.to(-page * this.pageWidth, { ...SETTLE, velocity: v.x });
                this._settleMedia();
                return;
            }

            const projectedY = this.y.value + project(v.y, 0.99);
            if (Math.abs(projectedY) > DISMISS_DISTANCE) {
                this.close(v);
            } else {
                // The release carried momentum, so a little bounce on the way back feels right
                this._settleMedia(v, 0.8);
            }
        }

        _pullProgress(offsetY) {
            return clamp(Math.abs(offsetY) / (window.innerHeight * 0.6), 0, 1);
        }

        _settleMedia(velocity = { x: 0, y: 0 }, dampingRatio = 1) {
            const spring = { dampingRatio, response: 0.35 };
            this.x.to(0, { ...spring, velocity: velocity.x });
            this.y.to(0, { ...spring, velocity: velocity.y });
            this.scale.to(1, SETTLE);
            this.crop.to(0, SETTLE);
            this.fade.to(1, SETTLE);
        }

        _hitMedia(x, y) {
            const s = this.slides[this.index];
            if (!s) return false;
            const r = s.media.getBoundingClientRect();
            return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
        }

        /* ============ Keyboard & resize ============ */

        _onKey(e) {
            if (!this.isOpen || document.querySelector('.dialog-layer')) return;
            if (e.key === 'Escape') {
                e.preventDefault();
                this.close();
            } else if (e.key === 'ArrowLeft') {
                e.preventDefault();
                this.go(this.index - 1);
            } else if (e.key === 'ArrowRight') {
                e.preventDefault();
                this.go(this.index + 1);
            } else if (e.key === 'Tab') {
                // Keep focus inside the viewer
                const focusable = [...this.el.querySelectorAll('button:not([disabled])')]
                    .filter((b) => b.offsetParent !== null);
                if (!focusable.length) return;
                const i = focusable.indexOf(document.activeElement);
                const next = e.shiftKey ? (i <= 0 ? focusable.length - 1 : i - 1) : (i + 1) % focusable.length;
                e.preventDefault();
                focusable[next].focus();
            }
        }

        _onResize() {
            this._layout();
            this.slides.forEach((s, i) => {
                s.slide.style.transform = `translate3d(${i * this.pageWidth}px, 0, 0)`;
                if (s.img) this._sizeSlide(i);
            });
            this.track.set(-this.index * this.pageWidth);
        }
    }

    window.Viewer = Viewer;
})();
