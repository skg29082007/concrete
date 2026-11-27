export async function request(path, options) {
  const response = await fetch('/api' + path, options);
  if (!response.ok) {
    let detail;
    try {
      detail = (await response.json()).detail;
    } catch {
      detail = null;
    }
    const message = Array.isArray(detail)
      ? detail.map(item => item.msg.replace(/^Value error, /, '')).join(' ')
      : detail;
    throw new Error(message || `Request failed (${response.status}).`);
  }
  return response.json();
}

export const dateLabel = date => new Intl.DateTimeFormat(undefined, {
  dateStyle: 'medium', timeStyle: 'short',
}).format(new Date(date));

export const value = (number, maximumFractionDigits = 2) =>
  number == null ? '—' : Number(number).toLocaleString(undefined, { maximumFractionDigits });
