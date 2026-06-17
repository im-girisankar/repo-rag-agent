/**
 * Client-side utility functions for the sample app.
 */

/**
 * Fetch JSON from a URL, returning a promise that resolves to the parsed data.
 * @param {string} url - The endpoint to call.
 * @param {RequestInit} [options] - Fetch options.
 * @returns {Promise<any>}
 */
export async function fetchJSON(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
  }
  return response.json();
}

/**
 * Debounce a function so it only fires after *wait* ms of inactivity.
 * @param {Function} fn - Function to debounce.
 * @param {number} wait - Debounce delay in milliseconds.
 * @returns {Function}
 */
export function debounce(fn, wait) {
  let timer;
  return function (...args) {
    clearTimeout(timer);
    timer = setTimeout(() => fn.apply(this, args), wait);
  };
}

/**
 * Format a UTC ISO date string to a human-readable local date.
 * @param {string} isoString
 * @returns {string}
 */
export function formatDate(isoString) {
  return new Date(isoString).toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}
