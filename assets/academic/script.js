(() => {
  'use strict';

  const list = document.getElementById('papers');
  const buttons = [...document.querySelectorAll('.filter')];
  const search = document.getElementById('paper-search');
  const sort = document.getElementById('paper-sort');
  const source = document.getElementById('citation-source');
  const results = document.getElementById('results-count');
  const empty = document.getElementById('empty-state');
  let topic = 'all';

  // Keep the original order and index the displayed text once.
  const papers = [...list.querySelectorAll('.paper')].map(card => ({
    card,
    year: Number(card.dataset.year),
    citations: card.dataset.citations ? Number(card.dataset.citations) : null,
    tags: card.dataset.tags.split(' '),
    text: [...card.querySelectorAll('h3, .paper-authors, .paper-venue > *, .paper-summary')]
      .map(element => element.textContent).join(' ').toLowerCase().replace(/\s+/g, ' ')
  }));

  // Index the complete author list before adding the disclosure control.
  for (const {card} of papers) {
    const rest = card.querySelector('.author-rest');
    if (!rest) continue;
    rest.id = 'authors-' + card.dataset.scholar;
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'author-toggle';
    toggle.setAttribute('aria-controls', rest.id);
    function showAuthors(expanded) {
      const focused = document.activeElement === toggle;
      rest.hidden = !expanded;
      toggle.setAttribute('aria-expanded', String(expanded));
      toggle.textContent = expanded ? 'Show less' : '…';
      toggle.title = expanded ? 'Collapse author list' : 'Show all authors';
      toggle.setAttribute('aria-label', toggle.title);
      if (expanded) rest.parentElement.append(toggle);
      else rest.after(toggle);
      if (focused) toggle.focus({preventScroll: true});
    }
    showAuthors(false);
    toggle.addEventListener('click', () => showAuthors(rest.hidden));
  }

  const numbers = new Intl.NumberFormat('en-US');
  function citationLabel(count) {
    if (count === null) return 'Citations not listed';
    if (count < 100) return count + (count === 1 ? ' citation' : ' citations');
    const step = count >= 10000 ? 1000 : 100;
    return numbers.format(Math.floor(count / step) * step) + '+ citations';
  }

  for (const {card, citations} of papers) {
    const id = card.dataset.scholar;
    if (!id) continue;
    const link = document.createElement('a');
    link.className = 'citation-count';
    link.href = 'https://scholar.google.com/citations?view_op=view_citation&user=p4zxPP8AAAAJ&citation_for_view=p4zxPP8AAAAJ:' + id;
    link.textContent = citationLabel(citations);
    if (citations !== null) {
      const exact = numbers.format(citations) + (citations === 1 ? ' citation' : ' citations');
      link.title = exact + ' on Google Scholar';
      link.setAttribute('aria-label', link.title);
    }
    card.querySelector('.paper-venue').append(link);
  }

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

  let appliedSort = 'selected';
  function sortPapers() {
    if (sort.value === appliedSort) return;
    appliedSort = sort.value;
    const ordered = [...papers];
    const byCitations = sort.value === 'citations';
    source.hidden = !byCitations;
    list.classList.toggle('by-citations', byCitations);
    if (byCitations) {
      // Stable sort preserves the original order for ties. Unknown counts come last.
      ordered.sort((a, b) => (b.citations ?? -1) - (a.citations ?? -1));
    } else if (sort.value !== 'selected') {
      const direction = sort.value === 'newest' ? -1 : 1;
      ordered.sort((a, b) => direction * (a.year - b.year));
    }
    list.replaceChildren(...ordered.map(paper => paper.card));
  }

  // Keep this view on the current history entry, without changing fresh visits.
  function rememberView() {
    const paperView = { topic, search: search.value, sort: sort.value };
    history.replaceState({ ...history.state, paperView }, '');
  }

  function selectTopic(button) {
    topic = button.dataset.filter;
    for (const item of buttons) {
      item.classList.toggle('active', item === button);
      item.setAttribute('aria-pressed', String(item === button));
    }
    filterPapers();
  }

  for (const button of buttons) {
    button.querySelector('span').textContent =
      papers.filter(paper => matchesTopic(paper, button.dataset.filter)).length;
    button.addEventListener('click', () => {
      selectTopic(button);
      rememberView();
    });
  }
  search.addEventListener('input', filterPapers);
  search.addEventListener('change', rememberView);
  sort.addEventListener('change', () => {
    sortPapers();
    rememberView();
  });
  // Browsers can restore form controls after scripts run, without firing change.
  function restoreView() {
    const saved = history.state?.paperView;
    if (saved) {
      sort.value = saved.sort;
      search.value = saved.search;
    }
    sortPapers();
    selectTopic(buttons.find(button => button.dataset.filter === (saved?.topic ?? topic)) || buttons[0]);
  }
  window.addEventListener('pageshow', restoreView);
  document.getElementById('reset-search').addEventListener('click', () => {
    search.value = '';
    sort.value = 'selected';
    sortPapers();
    buttons[0].click();
    search.focus();
  });
  restoreView();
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

// Track the visible section and reserve space for the sticky navigation.
(() => {
  const nav = document.querySelector('.top-nav');
  const items = [...nav.querySelectorAll('a')].map(link => ({
    link, section: document.getElementById(link.hash.slice(1))
  }));
  let current;
  function update() {
    const edge = nav.getBoundingClientRect().bottom;
    let next;
    for (const {link, section} of items) {
      if (section.getBoundingClientRect().top <= edge + 24) next = link;
    }
    // The last sections can share a scroll position when the page ends.
    if (window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2) {
      const target = items.find(({link}) => link.hash === location.hash);
      next = target && target.section.getBoundingClientRect().top >= edge - 1
        ? target.link : items[items.length - 1].link;
    }
    if (next === current) return;
    current?.removeAttribute('aria-current');
    next?.setAttribute('aria-current', 'location');
    current = next;
  }
  const observer = new ResizeObserver(() => {
    document.documentElement.style.setProperty('--bar-height', nav.offsetHeight + 'px');
    update();
  });
  observer.observe(nav);
  observer.observe(document.querySelector('main'));
  window.addEventListener('scroll', update, {passive: true});
  window.addEventListener('hashchange', update);
  update();
})();
