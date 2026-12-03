const HISTORY_KEY = "qasr.history.v1";
const REVIEW_KEY = "qasr.review.v1";
const THEME_KEY = "qasr.theme.v1";
const MAX_HISTORY = 12;
const MAX_REVIEW = 8;

function read(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function write(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage can be full or blocked (private mode); the session still works.
  }
}

export function loadHistory() {
  const value = read(HISTORY_KEY, []);
  return Array.isArray(value) ? value : [];
}

export function pushSession(entry) {
  const next = [entry, ...loadHistory()].slice(0, MAX_HISTORY);
  write(HISTORY_KEY, next);
  return next;
}

export function clearHistory() {
  write(HISTORY_KEY, []);
  return [];
}

export function loadReview() {
  const value = read(REVIEW_KEY, []);
  return Array.isArray(value) ? value : [];
}

export function upsertReview(entry) {
  const rest = loadReview().filter((r) => r.key !== entry.key);
  const next = [entry, ...rest].slice(0, MAX_REVIEW);
  write(REVIEW_KEY, next);
  return next;
}

export function removeReview(key) {
  const next = loadReview().filter((r) => r.key !== key);
  write(REVIEW_KEY, next);
  return next;
}

export function clearReview() {
  write(REVIEW_KEY, []);
  return [];
}

export function loadTheme() {
  const value = read(THEME_KEY, null);
  return value === "light" || value === "dark" ? value : "auto";
}

export function saveTheme(value) {
  write(THEME_KEY, value);
}
