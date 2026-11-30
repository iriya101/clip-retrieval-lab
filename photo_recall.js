const $ = id => document.getElementById(id);
const elements = Object.fromEntries(
  ["folder", "folder-form", "pick", "index", "status", "scan-progress", "search-form", "query",
   "search", "gallery-title", "count", "clear", "empty", "empty-title", "empty-note", "grid",
   "pagination", "previous", "next", "page-number", "preview", "preview-name", "preview-image",
   "preview-path", "copy-path", "original"].map(id => [id, $(id)]),
);
const examples = [...document.querySelectorAll("[data-query]")];
const number = new Intl.NumberFormat();
const pageSize = 24;
let library = { root: null, count: 0, scan: {} };
let searchQuery = "";
let offset = 0;
let total = 0;
let busy = false;
let picking = false;
let pollTimer;

async function api(route, payload) {
  const headers = { "X-Photo-Recall": document.body.dataset.token };
  const options = { headers };
  if (payload !== undefined) {
    options.method = "POST";
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(route, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || "The local service could not finish this request.");
  }
  return data;
}

function message(text = "", kind = "") {
  elements.status.textContent = text;
  elements.status.dataset.kind = kind;
}

function renderControls() {
  const scanning = library.scan.running;
  const locked = busy || scanning;
  elements.pick.disabled = locked || picking;
  elements.index.disabled = locked || picking;
  elements.folder.disabled = scanning;
  elements.index.textContent = library.root && elements.folder.value === library.root
    ? "Refresh index" : "Index folder";
  elements.query.disabled = locked || library.count === 0;
  elements.search.disabled = elements.query.disabled;
  elements.clear.hidden = !searchQuery;
  elements.clear.disabled = locked;
  elements.previous.disabled = locked || offset === 0;
  elements.next.disabled = locked || offset + pageSize >= total;
  for (const example of examples) example.disabled = elements.query.disabled;
}

function empty(title, detail) {
  elements.empty.hidden = false;
  elements["empty-title"].textContent = title;
  elements["empty-note"].textContent = detail;
}

function preview(photo) {
  if (!library.root) return;
  const media = `/photo/${photo.id}`;
  elements["preview-name"].textContent = photo.name;
  elements["preview-image"].src = `${media}/thumbnail`;
  elements["preview-image"].alt = photo.name;
  const separator = library.root.includes("\\") ? "\\" : "/";
  const root = library.root.endsWith(separator) ? library.root : library.root + separator;
  const path = root + photo.path.split("/").join(separator);
  elements["preview-path"].textContent = path;
  elements.original.href = `${media}/original`;
  elements["copy-path"].textContent = "Copy file path";
  elements.preview.showModal();
}

function tile(photo) {
  const button = document.createElement("button");
  button.className = "tile";
  button.type = "button";
  button.title = photo.path;
  const image = document.createElement("img");
  image.src = `/photo/${photo.id}/thumbnail`;
  image.loading = "lazy";
  image.alt = "";
  const name = document.createElement("span");
  name.className = "filename";
  name.textContent = photo.name;
  const folder = document.createElement("span");
  folder.className = "subfolder";
  const directory = photo.path.split("/").slice(0, -1).join("/");
  folder.textContent = directory || `${photo.width} × ${photo.height}`;
  button.append(image, name, folder);
  button.addEventListener("click", () => preview(photo));
  return button;
}

async function showGallery() {
  busy = true;
  renderControls();
  try {
    const { items, total: count } = searchQuery
      ? await api("/api/search", { query: searchQuery, offset })
      : await api(`/api/photos?offset=${offset}`);
    total = count;
    elements["gallery-title"].textContent = searchQuery ? `Results for “${searchQuery}”` : "Your photos";
    elements.count.textContent = items.length === 0 ? "" : searchQuery
      ? `${number.format(offset + 1)}–${number.format(offset + items.length)} of ${number.format(total)} photos, ranked by similarity`
      : `${number.format(total)} photos · newest files first`;
    elements.grid.replaceChildren(...items.map(tile));
    elements.empty.hidden = items.length !== 0;
    if (!items.length) {
      if (!library.root) empty("Start with a photo folder",
        "Photo Recall builds a local index. The first scan may download the search model.");
      else empty("No indexed photos in this folder", "Choose another folder or add JPG, PNG, or WebP files.");
    }
    elements.pagination.hidden = total <= pageSize;
    elements["page-number"].textContent = `Page ${Math.floor(offset / pageSize) + 1} of ${Math.ceil(total / pageSize)}`;
  } finally {
    busy = false;
    renderControls();
  }
}

function showScan(scan) {
  elements["scan-progress"].hidden = !scan.running;
  if (scan.running) {
    if (scan.total) {
      elements["scan-progress"].max = scan.total;
      elements["scan-progress"].value = scan.processed;
    } else {
      elements["scan-progress"].removeAttribute("value");
    }
    if (scan.phase === "discovering") message("Finding photos in the selected folder…");
    else if (scan.phase === "loading-model") message("Loading the search model. The first run may take a minute.");
    else message(`Indexing ${number.format(scan.processed)} of ${number.format(scan.total)} files…`);
  } else if (scan.phase === "error") {
    message(scan.error || "Indexing stopped. Check the folder and try again.", "error");
  } else if (scan.phase === "done") {
    const skipped = scan.skipped ? ` · ${number.format(scan.skipped)} skipped` : "";
    const removed = scan.removed ? ` · ${number.format(scan.removed)} removed` : "";
    message(`${number.format(scan.updated)} indexed · ${number.format(scan.reused)} reused${removed}${skipped}`);
  }
}

async function updateStatus(initial = false) {
  clearTimeout(pollTimer);
  try {
    const wasRunning = library.scan.running;
    library = await api("/api/status");
    if (initial) elements.folder.value = library.scan.target || library.root || "";
    renderControls();
    showScan(library.scan);
    if (library.scan.running) pollTimer = setTimeout(updateStatus, 500);
    if (initial || (wasRunning && !library.scan.running && library.scan.phase === "done")) {
      searchQuery = "";
      elements.query.value = "";
      offset = 0;
      await showGallery();
    }
  } catch (error) {
    message(error.message, "error");
  }
}

elements.folder.addEventListener("input", renderControls);
elements.pick.addEventListener("click", async () => {
  picking = true;
  renderControls();
  try {
    const { path } = await api("/api/pick", {});
    if (path) elements.folder.value = path;
  } catch (error) {
    message(error.message, "error");
  } finally {
    picking = false;
    renderControls();
  }
});

elements["folder-form"].addEventListener("submit", async event => {
  event.preventDefault();
  if (busy || library.scan.running) return;
  busy = true;
  renderControls();
  try {
    library = await api("/api/index", { path: elements.folder.value });
    if (library.scan.target) elements.folder.value = library.scan.target;
    showScan(library.scan);
    if (library.scan.running) {
      pollTimer = setTimeout(updateStatus, 250);
    } else {
      searchQuery = "";
      elements.query.value = "";
      offset = 0;
      await showGallery();
    }
  } catch (error) {
    message(error.message, "error");
  } finally {
    busy = false;
    renderControls();
  }
});

async function runSearch(query) {
  if (busy || library.scan.running || !library.count) return;
  const lastQuery = searchQuery;
  const lastOffset = offset;
  searchQuery = query;
  offset = 0;
  message();
  try {
    await showGallery();
  } catch (error) {
    searchQuery = lastQuery;
    offset = lastOffset;
    renderControls();
    message(error.message, "error");
  }
}

elements["search-form"].addEventListener("submit", event => {
  event.preventDefault();
  runSearch(elements.query.value.trim());
});
elements.clear.addEventListener("click", () => {
  elements.query.value = "";
  runSearch("");
});
for (const example of examples) {
  example.addEventListener("click", () => {
    elements.query.value = example.dataset.query;
    runSearch(example.dataset.query);
  });
}
for (const [name, direction] of [["previous", -1], ["next", 1]]) {
  elements[name].addEventListener("click", async () => {
    const lastOffset = offset;
    offset += direction * pageSize;
    try {
      await showGallery();
      elements["gallery-title"].scrollIntoView({ block: "start" });
    } catch (error) {
      offset = lastOffset;
      renderControls();
      message(error.message, "error");
    }
  });
}
elements["copy-path"].addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(elements["preview-path"].textContent);
    elements["copy-path"].textContent = "Copied";
  } catch {
    elements["copy-path"].textContent = "Select the path to copy";
  }
});
document.addEventListener("keydown", event => {
  if (event.key === "/" && !event.ctrlKey && !event.metaKey && !event.altKey
      && !["INPUT", "TEXTAREA"].includes(event.target.tagName)
      && !elements.preview.open && !elements.query.disabled) {
    event.preventDefault();
    elements.query.focus();
  }
});

updateStatus(true);
