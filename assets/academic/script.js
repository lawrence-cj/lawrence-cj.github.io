(() => {
  'use strict';

  const list = document.getElementById('papers');
  const buttons = [...document.querySelectorAll('.filter')];
  const search = document.getElementById('paper-search');
  const sort = document.getElementById('paper-sort');
  const results = document.getElementById('results-count');
  const empty = document.getElementById('empty-state');
  let topic = 'all';

  // Keep the original order and index the displayed text once.
  const papers = [...list.querySelectorAll('.paper')].map(card => ({
    card,
    year: Number(card.dataset.year),
    tags: card.dataset.tags.split(' '),
    text: [...card.querySelectorAll('h3, .paper-authors, .paper-venue')]
      .map(element => element.textContent).join(' ').toLowerCase().replace(/\s+/g, ' ')
  }));

  function matchesTopic(paper, filter) {
    return filter === 'all' || paper.tags.includes(filter);
  }

  function filterPapers() {
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const paper of papers) {
      const visible = matchesTopic(paper, topic) && words.every(word => paper.text.includes(word));
      paper.card.hidden = !visible;
      if (visible) shown++;
      else paper.card.querySelector('video')?.pause();
    }
    results.textContent = 'Showing ' + shown + ' of ' + papers.length + ' papers';
    empty.hidden = shown !== 0;
  }

  function sortPapers() {
    const ordered = [...papers];
    if (sort.value !== 'selected') {
      const direction = sort.value === 'newest' ? -1 : 1;
      ordered.sort((a, b) => direction * (a.year - b.year));
    }
    list.replaceChildren(...ordered.map(paper => paper.card));
  }

  for (const button of buttons) {
    button.querySelector('span').textContent =
      papers.filter(paper => matchesTopic(paper, button.dataset.filter)).length;
    button.addEventListener('click', () => {
      topic = button.dataset.filter;
      for (const item of buttons) {
        item.classList.toggle('active', item === button);
        item.setAttribute('aria-pressed', String(item === button));
      }
      filterPapers();
    });
  }
  search.addEventListener('input', filterPapers);
  sort.addEventListener('change', sortPapers);
  document.getElementById('reset-search').addEventListener('click', () => {
    search.value = '';
    sort.value = 'selected';
    sortPapers();
    buttons[0].click();
    search.focus();
  });
  filterPapers();
})();

(() => {
  const trigger = document.getElementById('email-button');
  const popover = document.getElementById('email-popover');
  function setOpen(open) {
    popover.hidden = !open;
    trigger.setAttribute('aria-expanded', String(open));
  }
  function dismiss() {
    setOpen(false);
    trigger.focus();
  }
  trigger.addEventListener('click', () => setOpen(popover.hidden));
  document.getElementById('email-close').addEventListener('click', dismiss);
  document.addEventListener('click', event => {
    if (!popover.hidden && !event.target.closest('.email-wrap')) setOpen(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !popover.hidden) dismiss();
  });
})();

(() => {
  if (!('IntersectionObserver' in window)) return;
  const previews = document.querySelectorAll('video[data-src]');
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const observer = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (isIntersecting && !motion.matches && !target.closest('.paper').hidden) {
        if (!target.src) target.src = target.dataset.src;
        target.play().catch(() => {});
      } else {
        target.pause();
      }
    }
  }, {rootMargin: '100px 0px'});

  function updatePreviews() {
    observer.disconnect();
    for (const video of previews) {
      if (motion.matches) video.pause();
      else observer.observe(video);
    }
  }
  updatePreviews();
  motion.addEventListener?.('change', updatePreviews);
})();

// One public request per repository, shared by all of its badges.
(() => {
  const repositories = new Map();
  for (const badge of document.querySelectorAll('.repo-stars[data-repo]')) {
    const repo = badge.dataset.repo.toLowerCase();
    if (!repositories.has(repo)) repositories.set(repo, []);
    repositories.get(repo).push(badge);
  }
  const formatter = new Intl.NumberFormat('en-US');
  repositories.forEach((badges, repo) => {
    const key = 'junsong-repo-stars:' + repo;
    function display(count) {
      const label = formatter.format(count);
      for (const badge of badges) {
        badge.querySelector('.star-count').textContent = label;
        badge.setAttribute('aria-label', label + ' GitHub stars for ' + badge.dataset.repo);
      }
    }
    let cached = null;
    try { cached = JSON.parse(localStorage.getItem(key)); } catch (_) {}
    if (cached && Number.isInteger(cached.count)) {
      display(cached.count);
      if (Date.now() - cached.time < 60 * 60 * 1000) return;
    }
    fetch('https://api.github.com/repos/' + repo)
      .then(response => { if (!response.ok) throw new Error('GitHub API unavailable'); return response.json(); })
      .then(data => {
        if (!Number.isInteger(data.stargazers_count)) return;
        display(data.stargazers_count);
        try { localStorage.setItem(key, JSON.stringify({count: data.stargazers_count, time: Date.now()})); } catch (_) {}
      })
      .catch(() => { /* Keep the verified count already rendered in the page. */ });
  });
})();

// Keep all three original videos available inline, without loading players before use.
document.querySelectorAll('.industry-load').forEach(button => {
  button.addEventListener('click', () => {
    const frame = button.parentElement.querySelector('iframe');
    frame.src = frame.dataset.src.replace('autoplay=0', 'autoplay=1');
    frame.hidden = false;
    button.hidden = true;
    frame.focus();
  });
});
