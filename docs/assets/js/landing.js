// LLMTivo landing: theme switch, nav state, scroll reveal, code and install tabs, copy.
// Adapted from the vectors landing, so a change there can be brought over.

document.addEventListener('DOMContentLoaded', () => {
  // Syntax highlighting: the bundled highlight.js is a self-contained IIFE that
  // auto-highlights every `pre code.hljs[data-lang]` element when it loads — no call needed here.

  // ---- Theme toggle (persisted; defaults to system preference) ----------
  const root = document.documentElement;
  const toggle = document.getElementById('theme-toggle');
  if (toggle) {
    toggle.addEventListener('click', () => {
      const next = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
      root.setAttribute('data-theme', next);
      try {
        localStorage.setItem('llmtivo-theme', next);
      } catch (e) {
        /* ignore */
      }
    });
  }

  // ---- Nav scroll state -------------------------------------------------
  const nav = document.querySelector('.nav');
  const onScroll = () => nav.classList.toggle('scrolled', window.pageYOffset > 40);
  onScroll();
  window.addEventListener('scroll', onScroll, { passive: true });

  // ---- Smooth anchor scroll --------------------------------------------
  document.querySelectorAll('a[href^="#"]').forEach((anchor) => {
    anchor.addEventListener('click', function (e) {
      const target = document.querySelector(this.getAttribute('href'));
      if (target) {
        e.preventDefault();
        const top = target.getBoundingClientRect().top + window.pageYOffset - 76;
        window.scrollTo({ top, behavior: 'smooth' });
      }
    });
  });

  // ---- Scroll reveal ----------------------------------------------------
  const revealEls = document.querySelectorAll('.reveal');
  const reveal = () => {
    const h = window.innerHeight;
    revealEls.forEach((el) => {
      if (el.getBoundingClientRect().top < h - 110) el.classList.add('visible');
    });
  };
  reveal();
  let ticking = false;
  window.addEventListener(
    'scroll',
    () => {
      if (!ticking) {
        window.requestAnimationFrame(() => {
          reveal();
          ticking = false;
        });
        ticking = true;
      }
    },
    { passive: true }
  );

  // ---- Code-showcase tabs (one per seam) -------------
  const codeTabs = document.querySelectorAll('.code-tab');
  const codePanels = document.querySelectorAll('.code-panel');
  codeTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      const key = tab.dataset.code;
      codeTabs.forEach((t) => t.classList.toggle('active', t === tab));
      codePanels.forEach((p) => p.classList.toggle('active', p.dataset.code === key));
    });
  });

  // ---- Install command (one per package manager) -----------------------
  const COORDS = {
    pip: { copy: 'pip install "llmtivo[pytest]"', show: 'pip install "llmtivo[pytest]"' },
    uv: { copy: 'uv add --dev "llmtivo[pytest]"', show: 'uv add --dev "llmtivo[pytest]"' },
    poetry: {
      copy: 'poetry add --group dev "llmtivo[pytest]"',
      show: 'poetry add --group dev "llmtivo[pytest]"',
    },
  };
  // Package-manager tabs are the .install-tab buttons that carry a data-target.
  const tabs = document.querySelectorAll('.install-tab[data-target]');
  const cmdText = document.getElementById('install-text');
  const cmdPrompt = document.getElementById('install-prompt');
  const copyBtn = document.getElementById('install-copy');
  let current = 'pip';

  const renderCmd = (key) => {
    const c = COORDS[key];
    if (!c) return;
    current = key;
    if (cmdText) cmdText.textContent = c.show;
    if (cmdPrompt) cmdPrompt.style.display = 'inline';
  };
  tabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      tabs.forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      renderCmd(tab.dataset.target);
    });
  });
  if (copyBtn) {
    copyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(COORDS[current].copy).then(() => {
        copyBtn.classList.add('copied');
        setTimeout(() => copyBtn.classList.remove('copied'), 1500);
      });
    });
  }
});
