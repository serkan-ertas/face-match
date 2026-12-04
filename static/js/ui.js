/**
 * FaceMatch - shared interface primitives
 *
 * Spring:          interruptible, velocity-aware animation (damping ratio + response)
 * VelocityTracker: pointer velocity from a short position history
 * project():       where a flick would come to rest (scroll-view deceleration)
 * rubberband():    progressive resistance past a boundary
 * confirmDialog(): alert-style confirmation, returns a Promise<boolean>
 * toast():         short, non-blocking status message
 */
(function () {
    'use strict';

    const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
    const reducedMotion = () => reducedMotionQuery.matches;

    /**
     * A spring that always animates from its current (presentation) value and
     * velocity. Calling to() mid-flight re-targets without a jump or a velocity
     * discontinuity, which is what makes every animation interruptible.
     *
     * dampingRatio: 1 = no overshoot, < 1 = bounce
     * response:     roughly how quickly the target is reached, in seconds
     */
    class Spring {
        constructor(value = 0, options = {}) {
            this.value = value;
            this.target = value;
            this.velocity = 0;
            this.onUpdate = options.onUpdate || null;
            this.onRest = options.onRest || null;
            this.restDelta = options.restDelta ?? 0.01;
            this._frame = null;
            this.configure({ dampingRatio: options.dampingRatio ?? 1, response: options.response ?? 0.4 });
        }

        configure({ dampingRatio = this.dampingRatio, response = this.response } = {}) {
            this.dampingRatio = dampingRatio;
            this.response = response;
            // Unit mass: convert the designer parameters to stiffness and damping
            this.stiffness = Math.pow((2 * Math.PI) / response, 2);
            this.damping = (4 * Math.PI * dampingRatio) / response;
            return this;
        }

        /** Animate toward target. Optional velocity (units/s) hands off a gesture's speed. */
        to(target, options = {}) {
            if (options.dampingRatio !== undefined || options.response !== undefined) {
                this.configure(options);
            }
            if (options.velocity !== undefined) this.velocity = options.velocity;
            this.target = target;
            this._run();
            return this;
        }

        /** Jump to a value with no animation (used while a finger tracks 1:1). */
        set(value) {
            this.stop();
            this.value = value;
            this.target = value;
            this.velocity = 0;
            if (this.onUpdate) this.onUpdate(value);
        }

        /** Freeze at the current presentation value. */
        stop() {
            if (this._frame !== null) cancelAnimationFrame(this._frame);
            this._frame = null;
        }

        get animating() {
            return this._frame !== null;
        }

        _run() {
            if (this._frame !== null) return;
            let last = performance.now();

            const tick = (now) => {
                // Clamp long frames (background tabs) so the simulation stays stable
                let remaining = Math.min((now - last) / 1000, 0.064);
                last = now;

                const step = 1 / 240;
                while (remaining > 0) {
                    const h = Math.min(step, remaining);
                    const force = -this.stiffness * (this.value - this.target) - this.damping * this.velocity;
                    this.velocity += force * h;
                    this.value += this.velocity * h;
                    remaining -= h;
                }

                const settled =
                    Math.abs(this.value - this.target) < this.restDelta &&
                    Math.abs(this.velocity) < this.restDelta * 10;

                if (settled) {
                    this.value = this.target;
                    this.velocity = 0;
                    this._frame = null;
                    if (this.onUpdate) this.onUpdate(this.value);
                    if (this.onRest) this.onRest(this.value);
                    return;
                }

                if (this.onUpdate) this.onUpdate(this.value);
                this._frame = requestAnimationFrame(tick);
            };

            this._frame = requestAnimationFrame(tick);
        }
    }

    /** Pointer velocity (px/s) from the last ~100ms of movement. */
    class VelocityTracker {
        constructor() {
            this.samples = [];
        }

        reset() {
            this.samples = [];
        }

        add(x, y, time = performance.now()) {
            this.samples.push({ x, y, time });
            while (this.samples.length > 2 && this.samples[0].time < time - 100) {
                this.samples.shift();
            }
        }

        get(now = performance.now()) {
            const s = this.samples;
            if (s.length < 2) return { x: 0, y: 0 };
            const first = s[0];
            const last = s[s.length - 1];
            // Finger stopped before lifting: no momentum
            if (now - last.time > 80) return { x: 0, y: 0 };
            const dt = (last.time - first.time) / 1000;
            if (dt <= 0) return { x: 0, y: 0 };
            return { x: (last.x - first.x) / dt, y: (last.y - first.y) / dt };
        }
    }

    /** Distance a flick travels before resting (scroll-style exponential decay). */
    function project(velocity, decelerationRate = 0.998) {
        return ((velocity / 1000) * decelerationRate) / (1 - decelerationRate);
    }

    /** The further past the bound, the less the element follows. */
    function rubberband(overshoot, dimension, constant = 0.55) {
        const sign = Math.sign(overshoot);
        const distance = Math.abs(overshoot);
        return sign * ((distance * dimension * constant) / (dimension + constant * distance));
    }

    /* ============ Navigation bar: scroll edge effect ============ */

    function initNavbar() {
        const nav = document.querySelector('.navbar');
        if (!nav) return;
        const update = () => nav.classList.toggle('scrolled', window.scrollY > 2);
        update();
        window.addEventListener('scroll', update, { passive: true });
    }

    /* ============ Alert-style confirmation ============ */

    function confirmDialog({ title, message, confirmLabel = 'OK', cancelLabel = 'Cancel', destructive = false }) {
        return new Promise((resolve) => {
            const previousFocus = document.activeElement;

            const layer = document.createElement('div');
            layer.className = 'dialog-layer';
            layer.innerHTML = `
                <div class="dialog-scrim"></div>
                <div class="dialog" role="alertdialog" aria-modal="true"
                     aria-labelledby="dialogTitle" aria-describedby="dialogMessage">
                    <div class="dialog-body">
                        <h2 class="dialog-title" id="dialogTitle"></h2>
                        <p class="dialog-message" id="dialogMessage"></p>
                    </div>
                    <div class="dialog-actions">
                        <button type="button" data-action="cancel"></button>
                        <button type="button" data-action="confirm"></button>
                    </div>
                </div>`;

            layer.querySelector('.dialog-title').textContent = title;
            layer.querySelector('.dialog-message').textContent = message;
            const cancelBtn = layer.querySelector('[data-action="cancel"]');
            const confirmBtn = layer.querySelector('[data-action="confirm"]');
            cancelBtn.textContent = cancelLabel;
            confirmBtn.textContent = confirmLabel;
            if (destructive) confirmBtn.classList.add('destructive');

            const dialog = layer.querySelector('.dialog');
            const scrim = layer.querySelector('.dialog-scrim');
            document.body.appendChild(layer);

            // Alerts arrive slightly large and settle; they leave with a plain fade
            const motion = !reducedMotion();
            const scale = new Spring(motion ? 1.12 : 1, { response: 0.3 });
            const opacity = new Spring(0, { response: 0.25 });
            const render = () => {
                dialog.style.transform = `scale(${scale.value})`;
                dialog.style.opacity = opacity.value;
                scrim.style.opacity = opacity.value;
            };
            scale.onUpdate = render;
            opacity.onUpdate = render;
            render();
            scale.to(1);
            opacity.to(1);

            // Safe choice is focused, so Enter never deletes by accident
            cancelBtn.focus();

            let done = false;
            const finish = (result) => {
                if (done) return;
                done = true;
                document.removeEventListener('keydown', onKey, true);
                opacity.onRest = () => {
                    layer.remove();
                    if (previousFocus && previousFocus.focus) previousFocus.focus();
                };
                opacity.to(0, { response: 0.2 });
                resolve(result);
            };

            const onKey = (e) => {
                if (e.key === 'Escape') {
                    e.preventDefault();
                    e.stopPropagation();
                    finish(false);
                } else if (e.key === 'Tab') {
                    e.preventDefault();
                    (document.activeElement === cancelBtn ? confirmBtn : cancelBtn).focus();
                }
            };

            document.addEventListener('keydown', onKey, true);
            cancelBtn.addEventListener('click', () => finish(false));
            confirmBtn.addEventListener('click', () => finish(true));
            scrim.addEventListener('click', () => finish(false));
        });
    }

    /* ============ Toast ============ */

    let toastEl = null;
    let toastTimer = null;

    function toast(message, duration = 3200) {
        if (!toastEl) {
            toastEl = document.createElement('div');
            toastEl.className = 'toast';
            toastEl.setAttribute('role', 'status');
            toastEl.setAttribute('aria-live', 'polite');
            document.body.appendChild(toastEl);
        }
        toastEl.textContent = message;
        // Force a style flush so a fresh toast always animates in
        void toastEl.offsetWidth;
        toastEl.classList.add('visible');
        clearTimeout(toastTimer);
        toastTimer = setTimeout(() => toastEl.classList.remove('visible'), duration);
    }

    /* ============ Init ============ */

    // Some mobile browsers only apply :active styles when a touch listener exists
    document.addEventListener('touchstart', () => { }, { passive: true });

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initNavbar);
    } else {
        initNavbar();
    }

    window.UI = { Spring, VelocityTracker, project, rubberband, reducedMotion, confirmDialog, toast };
})();
