"""Single-source-of-truth host-document JS bridge generator for ASGI and iframe modes."""

import json


def build_bridge_js(
    api_url: str,
    *,
    iframe_mode: bool = False,
    active_chat_id: str = "",
    active_specialist: str = "General Assistant",
) -> str:
    """Return the browser bridge JS for either direct ASGI host-doc or iframe fallback."""
    win_expr = "window.parent" if iframe_mode else "window"
    doc_expr = "window.parent.document" if iframe_mode else "document"
    chat_sync_block = (
        f"""
    const __initChatId = {json.dumps(active_chat_id)};
    const __initSpecialist = {json.dumps(active_specialist)};
    if (__initChatId) {{
        win.localStorage.setItem('bavatini-active-chat', __initChatId);
        const url = new URL(win.location.href);
        url.searchParams.set('chat_id', __initChatId);
        win.history.replaceState(null, '', url);
    }} else {{
        win.localStorage.removeItem('bavatini-active-chat');
        const url = new URL(win.location.href);
        url.searchParams.delete('chat_id');
        win.history.replaceState(null, '', url);
    }}
    function getActiveSpecialistName() {{
        return (__initSpecialist || 'General Assistant').trim() || 'General Assistant';
    }}
    function syncActiveChatFromDom() {{
        if (ttsState.activeChatId !== (__initChatId || null)) {{
            stopTts();
            ttsState.activeChatId = __initChatId || null;
        }}
    }}
        """
        if iframe_mode
        else """
    function getActiveSpecialistName() {
        const bridgeState = doc.querySelector('.bavatini-bridge-state');
        return (bridgeState?.dataset.activeSpecialist || 'General Assistant').trim() || 'General Assistant';
    }
    function syncActiveChatFromDom() {
        const marker = doc.querySelector('.bavatini-bridge-state[data-active-chat-id]');
        if (!marker) return;
        const activeChatId = marker.getAttribute('data-active-chat-id') || '';
        if (activeChatId === lastActiveChatId) return;
        const prevChatId = lastActiveChatId;
        lastActiveChatId = activeChatId;
        if (prevChatId !== undefined && ttsState.activeChatId !== (activeChatId || null)) {
            stopTts();
        }
        ttsState.activeChatId = activeChatId || null;
        const url = new URL(win.location.href);
        if (activeChatId) {
            win.localStorage.setItem('bavatini-active-chat', activeChatId);
            if (url.searchParams.get('chat_id') !== activeChatId) {
                url.searchParams.set('chat_id', activeChatId);
                win.history.replaceState(null, '', url);
            }
        } else {
            win.localStorage.removeItem('bavatini-active-chat');
            if (url.searchParams.has('chat_id')) {
                url.searchParams.delete('chat_id');
                win.history.replaceState(null, '', url);
            }
        }
    }
        """
    )

    body = """
(function() {
    const win = __WIN_EXPR__;
    const doc = __DOC_EXPR__;
    const ttsApiUrl = __API_URL__;
    let lastActiveChatId = undefined;
    let readyScheduled = false;
    let readyApplied = doc.documentElement.dataset.bavatiniReady === 'true';

    const MATERIAL_FALLBACK_SIGNS = {
        keyboard_double_arrow_right: '»',
        keyboard_double_arrow_left: '«',
        keyboard_arrow_down: '▾',
        keyboard_arrow_right: '▸',
        chevron_right: '▸',
        keyboard_arrow_up: '▴',
        close: '×',
        dark_mode: '☾',
        light_mode: '☀',
        attach_file: '+',
        add: '+',
        upload: '↑',
        comment: '+',
        search: '⌕',
        check: '✓',
        error: '!',
        warning: '!',
        info: 'i',
    };

    function replaceUnloadedMaterialIcons() {
        const fontLoaded = !doc.fonts
            || doc.fonts.check('16px "Material Symbols Rounded"');
        doc.querySelectorAll('[data-testid="stIconMaterial"]').forEach(el => {
            if (!el.dataset.materialName) {
                const raw = (el.textContent || '').trim();
                if (raw) el.dataset.materialName = raw;
            }
            const name = el.dataset.materialName;
            if (!name) return;
            if (fontLoaded) {
                if (el.textContent !== name) el.textContent = name;
            } else {
                const fallback = MATERIAL_FALLBACK_SIGNS[name]
                    || name.charAt(0).toUpperCase();
                if (el.textContent !== fallback) el.textContent = fallback;
            }
        });
    }

    function setLabel(selector, text) {
        doc.querySelectorAll(selector).forEach(button => {
            if (button.getAttribute('aria-label') !== text) button.setAttribute('aria-label', text);
            if (button.getAttribute('title') !== text) button.setAttribute('title', text);
        });
    }

    function syncThemeControl() {
        const dark = doc.documentElement.dataset.theme === 'dark';
        const themeLabel = dark ? 'Switch to light mode' : 'Switch to dark mode';
        doc.querySelectorAll('.st-key-theme_toggle_toolbar button').forEach(button => {
            if (button.getAttribute('aria-label') !== themeLabel) button.setAttribute('aria-label', themeLabel);
            if (button.getAttribute('title') !== themeLabel) button.setAttribute('title', themeLabel);
            const icon = button.querySelector('[data-testid="stIconMaterial"]');
            const name = dark ? 'light_mode' : 'dark_mode';
            if (icon && icon.textContent !== name) icon.textContent = name;
        });
        setLabel('.st-key-open_upload_popup button', 'Upload documents');
        setLabel('.st-key-specialist_selector_toolbar button', `Specialist: ${getActiveSpecialistName()}`);
        setLabel('[class*="st-key-edit_title_"] button', 'Edit conversation title');
        setLabel('[class*="st-key-save_title_"] button', 'Save title');
        setLabel('[class*="st-key-cancel_title_"] button', 'Cancel');
        doc.querySelectorAll('[class*="st-key-rename_input_"] input').forEach(input => {
            if (input.dataset.autoFocused !== '1') {
                input.dataset.autoFocused = '1';
                input.focus();
                input.select();
            }
        });
    }

    function applyTheme(theme) {
        doc.documentElement.dataset.theme = theme;
        if (doc.body) doc.body.dataset.theme = theme;
        win.localStorage.setItem('bavatini-theme', theme);
        doc.cookie = `bavatini-theme=${theme}; path=/; max-age=31536000; SameSite=Lax`;
        syncThemeControl();
    }

    const savedTheme = doc.documentElement.dataset.theme
        || win.localStorage.getItem('bavatini-theme')
        || 'light';
    applyTheme(savedTheme === 'dark' ? 'dark' : 'light');

    if (win.__bavatiniThemeToggleHandler) {
        doc.body.removeEventListener('click', win.__bavatiniThemeToggleHandler, true);
    }
    win.__bavatiniThemeToggleHandler = (event) => {
        const button = event.target.closest?.('.st-key-theme_toggle_toolbar button');
        if (!button) return;
        event.preventDefault();
        event.stopPropagation();
        event.stopImmediatePropagation();
        doc.body.dataset.themeReady = 'true';
        applyTheme(doc.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
    };
    doc.body.addEventListener('click', win.__bavatiniThemeToggleHandler, true);
    doc.body.dataset.bavatiniThemeToggleBound = 'true';

    const SPECIALIST_INSIDE_SELECTOR = '.st-key-specialist_selector_menu, .st-key-specialist_selector_toolbar';
    const SPECIALIST_SELF_CLOSING_SELECTOR = '.st-key-open_upload_popup, [class*="st-key-history_"], [class*="st-key-edit_title_"], .st-key-new_chat';

    function closeSpecialistMenu() {
        const menu = doc.querySelector('.st-key-specialist_selector_menu');
        if (!menu || menu.dataset.closing === '1') return;
        const toggleBtn = doc.querySelector('.st-key-specialist_selector_toolbar button');
        if (!toggleBtn) return;
        const activeEl = doc.activeElement;
        const shouldRestoreFocus = Boolean(
            activeEl
            && !activeEl.closest?.(SPECIALIST_INSIDE_SELECTOR)
            && activeEl.matches?.('input, textarea, [contenteditable="true"]')
        );
        menu.dataset.closing = '1';
        menu.style.display = 'none';
        toggleBtn.click();
        if (shouldRestoreFocus) {
            win.requestAnimationFrame(() => activeEl.focus?.({ preventScroll: true }));
        }
    }

    if (win.__bavatiniSpecialistPointerHandler) doc.removeEventListener('pointerdown', win.__bavatiniSpecialistPointerHandler, true);
    if (win.__bavatiniSpecialistFocusHandler) doc.removeEventListener('focusin', win.__bavatiniSpecialistFocusHandler, true);
    if (win.__bavatiniSpecialistKeyHandler) doc.removeEventListener('keydown', win.__bavatiniSpecialistKeyHandler, true);
    win.__bavatiniSpecialistPointerHandler = (event) => {
        if (!doc.querySelector('.st-key-specialist_selector_menu')) return;
        const target = event.target;
        if (target?.closest?.(SPECIALIST_INSIDE_SELECTOR) || target?.closest?.(SPECIALIST_SELF_CLOSING_SELECTOR)) return;
        closeSpecialistMenu();
    };
    win.__bavatiniSpecialistFocusHandler = (event) => {
        if (!doc.querySelector('.st-key-specialist_selector_menu')) return;
        const target = event.target;
        if (target?.closest?.(SPECIALIST_INSIDE_SELECTOR) || target?.closest?.(SPECIALIST_SELF_CLOSING_SELECTOR)) return;
        closeSpecialistMenu();
    };
    win.__bavatiniSpecialistKeyHandler = (event) => {
        if (event.key !== 'Escape' || !doc.querySelector('.st-key-specialist_selector_menu')) return;
        closeSpecialistMenu();
    };
    doc.addEventListener('pointerdown', win.__bavatiniSpecialistPointerHandler, true);
    doc.addEventListener('focusin', win.__bavatiniSpecialistFocusHandler, true);
    doc.addEventListener('keydown', win.__bavatiniSpecialistKeyHandler, true);

    if (win.__bavatiniRenameKeyHandler) doc.removeEventListener('keydown', win.__bavatiniRenameKeyHandler, true);
    win.__bavatiniRenameKeyHandler = (event) => {
        if (event.key !== 'Escape') return;
        const inputWrap = event.target?.closest?.('[class*="st-key-rename_input_"]');
        if (!inputWrap) return;
        const form = inputWrap.closest?.('[class*="st-key-chat_edit_row_"], [data-testid="stForm"], [class*="st-key-rename_form_"]');
        const cancelBtn = form?.querySelector?.('[class*="st-key-cancel_title_"] button');
        if (!cancelBtn) return;
        event.preventDefault();
        event.stopPropagation();
        cancelBtn.click();
    };
    doc.addEventListener('keydown', win.__bavatiniRenameKeyHandler, true);

    const TTS_BASE_SPEED = 0.9;
    const TTS_DEFAULT_SPEED = 0.9;
    const TTS_SPEED_STORAGE_KEY = 'bavatini-tts-speed-v2';
    const TTS_SPEED_STEPS = [0.75, 0.9, 1, 1.25, 1.5, 1.75, 2];
    const TTS_SEEK_SECONDS = 10;

    function readSavedTtsSpeed() {
        const raw = Number(win.localStorage.getItem(TTS_SPEED_STORAGE_KEY));
        return TTS_SPEED_STEPS.includes(raw) ? raw : TTS_DEFAULT_SPEED;
    }

    const ttsState = win.__bavatiniTtsState || (
        win.__bavatiniTtsState = {
            audio: null,
            controller: null,
            activeText: null,
            activeChatId: null,
            isPaused: false,
            speed: readSavedTtsSpeed(),
            errorTimers: new WeakMap(),
            cache: new Map(),
        }
    );
    if (!TTS_SPEED_STEPS.includes(ttsState.speed)) ttsState.speed = readSavedTtsSpeed();
    if (typeof ttsState.isPaused !== 'boolean') ttsState.isPaused = false;

    const TTS_LABELS = {
        idle: 'Listen to answer',
        loading: 'Loading audio\\u2026 Click to cancel',
        playing: 'Pause reading',
        paused: 'Resume reading',
        error: 'Retry reading answer',
    };

    function formatTtsSpeed(speed) { return `${speed}x`; }

    function applyPlaybackRate(audio, speed) {
        if (!audio) return;
        audio.playbackRate = speed / TTS_BASE_SPEED;
        if ('preservesPitch' in audio) audio.preservesPitch = true;
        if ('mozPreservesPitch' in audio) audio.mozPreservesPitch = true;
        if ('webkitPreservesPitch' in audio) audio.webkitPreservesPitch = true;
    }

    function syncSpeedButtons() {
        const speedLabel = formatTtsSpeed(ttsState.speed);
        const ariaLabel = `Voice speed ${speedLabel}`;
        doc.querySelectorAll('.tts-speed-btn').forEach(button => {
            if (button.textContent !== speedLabel) button.textContent = speedLabel;
            if (button.getAttribute('aria-label') !== ariaLabel) button.setAttribute('aria-label', ariaLabel);
        });
    }

    function setTtsPlayerState(player, nextState, message = '') {
        if (!player) return;
        const prevTimer = ttsState.errorTimers.get(player);
        if (prevTimer) { win.clearTimeout(prevTimer); ttsState.errorTimers.delete(player); }
        player.dataset.ttsState = nextState;
        const statusEl = player.querySelector('.tts-status-label');
        if (statusEl && statusEl.textContent !== message) statusEl.textContent = message;
        const button = player.querySelector('.tts-play-btn');
        if (button) {
            const label = TTS_LABELS[nextState] || TTS_LABELS.idle;
            if (button.getAttribute('aria-label') !== label) button.setAttribute('aria-label', label);
            if (button.getAttribute('title') !== label) button.setAttribute('title', label);
        }
    }

    function stopTts() {
        if (ttsState.controller) { const ctrl = ttsState.controller; ttsState.controller = null; ctrl.abort(); }
        if (ttsState.audio) {
            const audio = ttsState.audio;
            ttsState.audio = null;
            audio.onended = null;
            audio.onerror = null;
            audio.pause();
            audio.src = '';
        }
        ttsState.isPaused = false;
        ttsState.activeText = null;
        doc.querySelectorAll(
            '.tts-player[data-tts-state="playing"], .tts-player[data-tts-state="paused"], .tts-player[data-tts-state="loading"]'
        ).forEach(player => setTtsPlayerState(player, 'idle', ''));
    }

    function showTtsError(player, message) {
        if (!player) return;
        setTtsPlayerState(player, 'error', message || 'Audio unavailable');
        const timer = win.setTimeout(() => {
            ttsState.errorTimers.delete(player);
            if (player.dataset.ttsState === 'error') setTtsPlayerState(player, 'idle', '');
        }, 3500);
        ttsState.errorTimers.set(player, timer);
    }

    function seekTts(deltaSeconds) {
        if (!ttsState.audio) return;
        const current = Number.isFinite(ttsState.audio.currentTime) ? ttsState.audio.currentTime : 0;
        let next = Math.max(0, current + deltaSeconds);
        if (Number.isFinite(ttsState.audio.duration) && ttsState.audio.duration > 0) {
            next = Math.min(ttsState.audio.duration, next);
        }
        ttsState.audio.currentTime = next;
    }

    function makeIconBtn(cls, iconCls, title) {
        const btn = doc.createElement('button');
        btn.type = 'button';
        btn.className = cls;
        btn.title = title;
        btn.setAttribute('aria-label', title);
        const icon = doc.createElement('span');
        icon.className = iconCls;
        icon.setAttribute('aria-hidden', 'true');
        btn.appendChild(icon);
        return btn;
    }

    function ensureTtsControls() {
        doc.querySelectorAll('.tts-player').forEach(player => {
            const playBtn = player.querySelector('.tts-play-btn');
            if (!playBtn) return;
            let controls = player.querySelector('.tts-controls');
            if (!controls) {
                controls = doc.createElement('div');
                controls.className = 'tts-controls';
                player.appendChild(controls);
            }
            let speedBtn = controls.querySelector('.tts-speed-btn') || player.querySelector('.tts-speed-btn');
            if (!speedBtn) {
                speedBtn = doc.createElement('button');
                speedBtn.type = 'button';
                speedBtn.className = 'tts-speed-btn';
                speedBtn.title = 'Change voice speed';
                const label = formatTtsSpeed(ttsState.speed);
                speedBtn.textContent = label;
                speedBtn.setAttribute('aria-label', `Voice speed ${label}`);
            }
            const rewindBtn = controls.querySelector('.tts-rewind-btn') || player.querySelector('.tts-rewind-btn')
                || makeIconBtn('tts-rewind-btn', 'tts-rewind-icon', 'Rewind 10 seconds');
            const forwardBtn = controls.querySelector('.tts-forward-btn') || player.querySelector('.tts-forward-btn')
                || makeIconBtn('tts-forward-btn', 'tts-forward-icon', 'Forward 10 seconds');
            const stopBtn = controls.querySelector('.tts-stop-btn') || player.querySelector('.tts-stop-btn')
                || makeIconBtn('tts-stop-btn', 'tts-stop-icon', 'Stop reading');
            if (
                controls.children.length !== 5
                || controls.children[0] !== speedBtn
                || controls.children[1] !== rewindBtn
                || controls.children[2] !== forwardBtn
                || controls.children[3] !== stopBtn
                || controls.children[4] !== playBtn
            ) {
                controls.append(speedBtn, rewindBtn, forwardBtn, stopBtn, playBtn);
            }
        });
    }

    function syncTtsButtons() {
        ensureTtsControls();
        syncSpeedButtons();
        if (!ttsState.activeText) return;
        const desiredState = ttsState.controller
            ? 'loading'
            : (ttsState.audio ? (ttsState.isPaused ? 'paused' : 'playing') : null);
        if (!desiredState) return;
        doc.querySelectorAll('.tts-play-btn').forEach(button => {
            if ((button.dataset.ttsText || '').trim() !== ttsState.activeText) return;
            const player = button.closest('.tts-player');
            if (player && player.dataset.ttsState !== desiredState) setTtsPlayerState(player, desiredState, '');
        });
    }

    function playTtsUrl(player, text, objectUrl) {
        const audio = new win.Audio(objectUrl);
        ttsState.audio = audio;
        ttsState.activeText = text;
        ttsState.isPaused = false;
        applyPlaybackRate(audio, ttsState.speed);
        setTtsPlayerState(player, 'playing', '');
        syncSpeedButtons();
        audio.onended = () => { if (ttsState.audio === audio) stopTts(); };
        audio.onerror = () => { if (ttsState.audio === audio) { stopTts(); showTtsError(player, 'Playback failed'); } };
        audio.play().catch(() => { if (ttsState.audio === audio) { stopTts(); showTtsError(player, 'Playback blocked'); } });
    }

    __CHAT_SYNC_BLOCK__

    if (win.__bavatiniTtsClickHandler) {
        doc.body.removeEventListener('click', win.__bavatiniTtsClickHandler, true);
    }
    win.__bavatiniTtsClickHandler = async (event) => {
        if (event.target.closest?.('.tts-rewind-btn')) { event.preventDefault(); event.stopPropagation(); seekTts(-TTS_SEEK_SECONDS); return; }
        if (event.target.closest?.('.tts-forward-btn')) { event.preventDefault(); event.stopPropagation(); seekTts(TTS_SEEK_SECONDS); return; }
        if (event.target.closest?.('.tts-stop-btn')) { event.preventDefault(); event.stopPropagation(); stopTts(); return; }
        if (event.target.closest?.('.tts-speed-btn')) {
            event.preventDefault();
            event.stopPropagation();
            const idx = TTS_SPEED_STEPS.indexOf(ttsState.speed);
            ttsState.speed = TTS_SPEED_STEPS[(idx + 1) % TTS_SPEED_STEPS.length];
            win.localStorage.setItem(TTS_SPEED_STORAGE_KEY, String(ttsState.speed));
            if (ttsState.audio) applyPlaybackRate(ttsState.audio, ttsState.speed);
            syncSpeedButtons();
            return;
        }
        const button = event.target.closest?.('.tts-play-btn');
        if (!button) return;
        const player = button.closest('.tts-player');
        const text = (button.dataset.ttsText || '').trim();
        if (!player || !text) return;
        event.preventDefault();
        event.stopPropagation();
        if (player.dataset.ttsState === 'loading') { stopTts(); return; }
        if (player.dataset.ttsState === 'playing' && ttsState.audio && ttsState.activeText === text) {
            ttsState.audio.pause(); ttsState.isPaused = true; setTtsPlayerState(player, 'paused', ''); return;
        }
        if (player.dataset.ttsState === 'paused' && ttsState.audio && ttsState.activeText === text) {
            applyPlaybackRate(ttsState.audio, ttsState.speed); ttsState.isPaused = false; setTtsPlayerState(player, 'playing', '');
            ttsState.audio.play().catch(() => { stopTts(); showTtsError(player, 'Playback blocked'); });
            return;
        }
        stopTts();
        ttsState.activeText = text;
        if (ttsState.cache.has(text)) { playTtsUrl(player, text, ttsState.cache.get(text)); return; }
        const controller = new AbortController();
        ttsState.controller = controller;
        setTtsPlayerState(player, 'loading', '');
        try {
            const response = await fetch(`${ttsApiUrl}/tts`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, speed: TTS_BASE_SPEED }),
                signal: controller.signal,
            });
            if (ttsState.controller !== controller) return;
            if (!response.ok) {
                let detail = 'Audio unavailable';
                try { const payload = await response.json(); if (payload?.detail) detail = payload.detail; } catch (_err) {}
                ttsState.controller = null; ttsState.activeText = null; showTtsError(player, detail); return;
            }
            const blob = await response.blob();
            if (ttsState.controller !== controller) return;
            ttsState.controller = null;
            const objectUrl = win.URL.createObjectURL(blob);
            ttsState.cache.set(text, objectUrl);
            if (ttsState.cache.size > 20) {
                const oldestKey = ttsState.cache.keys().next().value;
                const oldestUrl = ttsState.cache.get(oldestKey);
                ttsState.cache.delete(oldestKey);
                if (oldestUrl) win.URL.revokeObjectURL(oldestUrl);
            }
            playTtsUrl(player, text, objectUrl);
        } catch (err) {
            if (err?.name === 'AbortError') return;
            if (ttsState.controller === controller) {
                ttsState.controller = null; ttsState.activeText = null; showTtsError(player, 'Cannot reach TTS service');
            }
        }
    };
    doc.body.addEventListener('click', win.__bavatiniTtsClickHandler, true);

    function fillChatInput(text) {
        const textarea = doc.querySelector('[data-testid="stChatInputTextArea"], [data-testid="stChatInput"] textarea');
        if (!textarea || textarea.disabled) return false;
        const descriptor = win.HTMLTextAreaElement && Object.getOwnPropertyDescriptor(win.HTMLTextAreaElement.prototype, 'value');
        if (descriptor?.set) descriptor.set.call(textarea, text); else textarea.value = text;
        textarea._valueTracker?.setValue?.(text === '' ? ' ' : '');
        textarea.dispatchEvent(new win.Event('input', { bubbles: true }));
        textarea.dispatchEvent(new win.Event('change', { bubbles: true }));
        textarea.focus();
        try { textarea.setSelectionRange(text.length, text.length); } catch (_err) {}
        return true;
    }

    if (win.__bavatiniReuseClickHandler) doc.body.removeEventListener('click', win.__bavatiniReuseClickHandler, true);
    win.__bavatiniReuseClickHandler = (event) => {
        const button = event.target.closest?.('.user-reuse-btn');
        if (!button) return;
        const question = button.dataset.reuseQuestion || '';
        if (!question.trim()) return;
        event.preventDefault(); event.stopPropagation();
        fillChatInput(question);
        win.navigator?.clipboard?.writeText?.(question)?.catch?.(() => {});
        button.dataset.reuseState = 'copied';
        if (button.__reuseTimer) win.clearTimeout(button.__reuseTimer);
        button.__reuseTimer = win.setTimeout(() => { delete button.dataset.reuseState; button.__reuseTimer = null; }, 1100);
    };
    doc.body.addEventListener('click', win.__bavatiniReuseClickHandler, true);

    function positionWelcome() {
        if (!doc.querySelector('.main-header')) return;
        const main = doc.querySelector('.stMain');
        if (main) main.scrollTop = 0;
    }

    function syncDefaultSidebarState() {
        const mode = win.innerWidth <= 768 ? 'mobile' : 'desktop';
        if (win.__bavatiniSidebarBreakpoint === mode) return;
        const sidebar = doc.querySelector('[data-testid="stSidebar"]');
        if (!sidebar) return;
        win.__bavatiniSidebarBreakpoint = mode;
        const expanded = sidebar.getAttribute('aria-expanded') === 'true';
        if (mode === 'mobile' && expanded) {
            doc.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click();
        } else if (mode === 'desktop' && !expanded) {
            doc.querySelector('[data-testid="stExpandSidebarButton"] button, [data-testid="stSidebarCollapsedControl"] button, [data-testid="stExpandSidebarButton"]')?.click();
        }
    }

    function markReadyWhenMounted() {
        if (readyApplied || readyScheduled) return;
        const hasBridgeOrChrome = Boolean(
            doc.querySelector('.bavatini-bridge-state')
            || (doc.querySelector('.st-key-theme_toggle_toolbar button') && doc.querySelector('[data-testid="stChatInput"]'))
        );
        const hasBrand = Boolean(doc.querySelector('.brand-logo-wrap'));
        const hasSkeleton = Boolean(doc.querySelector('[data-testid="stSkeleton"]'));
        if (!hasBridgeOrChrome || !hasBrand || hasSkeleton) return;
        readyScheduled = true;
        alignComposerControls();
        win.requestAnimationFrame(() => {
            win.requestAnimationFrame(() => {
                readyApplied = true;
                doc.documentElement.dataset.bavatiniReady = 'true';
                positionWelcome();
            });
        });
    }

    function alignComposerControls() {
        syncActiveChatFromDom();
        syncThemeControl();
        replaceUnloadedMaterialIcons();
        syncDefaultSidebarState();
        syncTtsButtons();
        const submitBtn = doc.querySelector('[data-testid="stChatInputSubmitButton"]');
        const stopWrap = doc.querySelector('.st-key-stop_request');
        if (submitBtn && stopWrap) {
            const rect = submitBtn.getBoundingClientRect();
            if (rect.width && rect.height) {
                stopWrap.style.position = 'fixed';
                stopWrap.style.top = (rect.top + rect.height / 2) + 'px';
                stopWrap.style.left = (rect.left + rect.width / 2) + 'px';
                stopWrap.style.right = 'auto';
                stopWrap.style.bottom = 'auto';
                stopWrap.style.transform = 'translate(-50%, -50%)';
                stopWrap.style.margin = '0';
                stopWrap.style.zIndex = '102';
            }
        }
        const mainEl = doc.querySelector('.stMain');
        if (mainEl && mainEl.clientWidth > 0) {
            const nextMainWidth = Math.round(mainEl.clientWidth) + 'px';
            if (doc.documentElement.style.getPropertyValue('--chat-main-width') !== nextMainWidth) {
                doc.documentElement.style.setProperty('--chat-main-width', nextMainWidth);
            }
        }
        const drawer = doc.querySelector('.st-key-knowledge_upload_drawer');
        const sidebarForDrawer = doc.querySelector('[data-testid="stSidebar"]');
        if (drawer && sidebarForDrawer) {
            const sidebarRect = sidebarForDrawer.getBoundingClientRect();
            const left = sidebarRect.width > 0 && sidebarRect.right > 0 ? Math.round(sidebarRect.right) : 0;
            const leftPx = left + 'px';
            const widthPx = Math.max(win.innerWidth - left, 0) + 'px';
            if (drawer.style.left !== leftPx) drawer.style.left = leftPx;
            if (drawer.style.width !== widthPx) drawer.style.width = widthPx;
        }
        markReadyWhenMounted();
    }

    win.__bavatiniReady = markReadyWhenMounted;
    const observer = new MutationObserver(alignComposerControls);
    observer.observe(doc.body, { childList: true, subtree: true });
    const resizeObserver = new ResizeObserver(alignComposerControls);
    resizeObserver.observe(doc.body);
    const sidebarEl = doc.querySelector('[data-testid="stSidebar"]');
    if (sidebarEl) resizeObserver.observe(sidebarEl);
    const mainElForResize = doc.querySelector('.stMain');
    if (mainElForResize) resizeObserver.observe(mainElForResize);
    win.addEventListener('resize', alignComposerControls);
    win.__stopBtnCleanup?.();
    win.__stopBtnCleanup = function() {
        observer.disconnect();
        resizeObserver.disconnect();
        win.removeEventListener('resize', alignComposerControls);
    };
    alignComposerControls();
    doc.fonts?.ready?.then(replaceUnloadedMaterialIcons);
    positionWelcome();
    const timer = win.setInterval(positionWelcome, 100);
    win.setTimeout(() => win.clearInterval(timer), 2500);
    win.setTimeout(() => {
        readyApplied = true;
        doc.documentElement.dataset.bavatiniReady = 'true';
    }, 3500);
})();
"""
    return (
        body.replace("__WIN_EXPR__", win_expr)
        .replace("__DOC_EXPR__", doc_expr)
        .replace("__API_URL__", json.dumps(api_url))
        .replace("__CHAT_SYNC_BLOCK__", chat_sync_block)
    )
