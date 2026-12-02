// Example-image album shared by index.html and gap.html.
// renderAlbum(el, kind, onPick) draws thumbnails from samples.json; clicking one
// fetches the full image and hands onPick(File, item) a real File, so the page's
// normal upload path runs unchanged. Returns the loaded items.
async function renderAlbum(el, kind, onPick) {
  const base = 'samples/';
  let items = [];
  try {
    const res = await fetch(base + 'samples.json');
    items = (await res.json())[kind] || [];
  } catch {
    el.style.display = 'none';
    return [];
  }
  const esc = (s) => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  el.innerHTML = items.map((it, i) => `
    <button type="button" class="thumb" data-i="${i}" title="${esc(it.label)}">
      <img src="${base + it.thumb}" alt="${esc(it.label)}" loading="lazy">
      <span>${esc(it.label)}</span>
    </button>`).join('');
  el.querySelectorAll('.thumb').forEach(btn => btn.addEventListener('click', async () => {
    const it = items[+btn.dataset.i];
    const blob = await (await fetch(base + it.file)).blob();
    onPick(new File([blob], it.file.split('/').pop(), { type: blob.type }), it);
    el.querySelectorAll('.thumb').forEach(b => b.classList.toggle('active', b === btn));
  }));
  return items;
}

// Fetch several samples as Files (for "scan all").
async function albumFiles(items) {
  return Promise.all(items.map(async it => {
    const blob = await (await fetch('samples/' + it.file)).blob();
    return new File([blob], it.file.split('/').pop(), { type: blob.type });
  }));
}
