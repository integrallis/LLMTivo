// LLMTivo landing: theme switch, nav state, install tabs, copy to clipboard.

document.addEventListener('DOMContentLoaded', () => {
    // ---- Theme toggle (persisted; defaults to system preference) ----------
    const root = document.documentElement;
    const toggle = document.getElementById('theme-toggle');
    if (toggle) {
        toggle.addEventListener('click', () => {
            const next = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
            root.setAttribute('data-theme', next);
            try { localStorage.setItem('llmtivo-theme', next); } catch (e) { /* ignore */ }
        });
    }

    // ---- Nav scroll state -------------------------------------------------
    const nav = document.querySelector('.nav');
    const onScroll = () => nav.classList.toggle('scrolled', window.pageYOffset > 40);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });

    // ---- Tabbed install widget -------------------------------------------
    const COMMANDS = {
        pip:    { copy: 'pip install "llmtivo[pytest]"', show: 'pip install "llmtivo[pytest]"', prompt: true },
        uv:     { copy: 'uv add --dev "llmtivo[pytest]"', show: 'uv add --dev "llmtivo[pytest]"', prompt: true },
        poetry: { copy: 'poetry add --group dev "llmtivo[pytest]"', show: 'poetry add --group dev "llmtivo[pytest]"', prompt: true },
    };
    const tabs = document.querySelectorAll('.install-tab');
    const cmdText = document.getElementById('install-text');
    const cmdPrompt = document.getElementById('install-prompt');
    const copyBtn = document.getElementById('install-copy');
    let current = 'pip';

    const renderCmd = key => {
        const c = COMMANDS[key];
        current = key;
        if (cmdText) cmdText.textContent = c.show;
        if (cmdPrompt) cmdPrompt.style.display = c.prompt ? 'inline' : 'none';
    };
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            tabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            renderCmd(tab.dataset.target);
        });
    });
    if (copyBtn) {
        copyBtn.addEventListener('click', () => {
            navigator.clipboard.writeText(COMMANDS[current].copy).then(() => {
                copyBtn.classList.add('copied');
                setTimeout(() => copyBtn.classList.remove('copied'), 1500);
            });
        });
    }
});
