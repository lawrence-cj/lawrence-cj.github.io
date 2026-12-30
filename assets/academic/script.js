(() => {
  'use strict';
  const list = document.getElementById('papers');
  const cards = [...list.querySelectorAll('.paper')];
  const buttons = [...document.querySelectorAll('.filter')];
  const search = document.getElementById('paper-search');
  const sort = document.getElementById('paper-sort');
  let topic = 'all';
  buttons.forEach(button => {
    const count = cards.filter(card => button.dataset.filter === 'all' || card.dataset.tags.split(' ').includes(button.dataset.filter)).length;
    button.querySelector('span').textContent = count;
    button.addEventListener('click', () => {
      topic = button.dataset.filter;
      buttons.forEach(item => { const active = item === button; item.classList.toggle('active', active); item.setAttribute('aria-pressed', active); });
      render();
    });
  });
  function render() {
    const query = search.value.trim().toLowerCase();
    let shown = 0;
    const sorted = [...cards].sort((a,b) => sort.value === 'selected' ? Number(a.dataset.index)-Number(b.dataset.index) : (sort.value === 'newest' ? -1 : 1) * (Number(a.dataset.year)-Number(b.dataset.year)) || Number(a.dataset.index)-Number(b.dataset.index));
    sorted.forEach(card => {
      const visible = (topic === 'all' || card.dataset.tags.split(' ').includes(topic)) && (!query || query.split(/\s+/).every(word => card.dataset.search.includes(word)));
      card.hidden = !visible;
      if(visible) shown++;
      else card.querySelector('video')?.pause();
      list.appendChild(card);
    });
    document.getElementById('results-count').textContent = `Showing ${shown} of ${cards.length} papers`;
    document.getElementById('empty-state').hidden = shown !== 0;
  }
  search.addEventListener('input', render);
  sort.addEventListener('change', render);
  document.getElementById('reset-search').addEventListener('click', () => { search.value = ''; sort.value = 'selected'; buttons[0].click(); search.focus(); });
  render();
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const observer = new IntersectionObserver(entries => entries.forEach(({ target, isIntersecting }) => {
    if (isIntersecting && !target.closest('.paper').hidden && !reduced) {
      if (!target.src) target.src = target.dataset.src;
      target.play().catch(() => {});
    } else target.pause();
  }), { rootMargin: '100px 0px', threshold: 0.05 });
  document.querySelectorAll('video[data-src]').forEach(video => observer.observe(video));
  const emailButton = document.getElementById('email-button');
  const popover = document.getElementById('email-popover');
  const close = () => { popover.hidden = true; emailButton.setAttribute('aria-expanded', 'false'); };
  emailButton.addEventListener('click', () => { popover.hidden = !popover.hidden; emailButton.setAttribute('aria-expanded', String(!popover.hidden)); });
  document.getElementById('email-close').addEventListener('click', () => { close(); emailButton.focus(); });
  document.addEventListener('click', event => { if(!event.target.closest('.email-wrap')) close(); });
  document.addEventListener('keydown', event => { if(event.key === 'Escape') close(); });
})();

// One public request per repository, shared by all of its badges.
(() => {
  const badges = [...document.querySelectorAll('.repo-stars[data-repo]')];
  const repositories = [...new Set(badges.map(b => b.dataset.repo.toLowerCase()))];
  const formatter = new Intl.NumberFormat('en-US');
  repositories.forEach(repo => {
    const key = 'junsong-repo-stars:' + repo;
    const display = count => badges.filter(b => b.dataset.repo.toLowerCase() === repo).forEach(b => { b.querySelector('.star-count').textContent = formatter.format(count); });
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
