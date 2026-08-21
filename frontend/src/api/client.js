const API_BASE = import.meta.env.VITE_API_URL || '';

export async function getHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

export async function postInference(file) {
  const formData = new FormData();
  formData.append('file', file);
  const token = import.meta.env.VITE_API_TOKEN || '';
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  const res = await fetch(`${API_BASE}/api/inference`, {
    method: 'POST',
    headers,
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: res.statusText }));
    throw new Error(err.error || `Inference failed: ${res.status}`);
  }
  return res.json();
}

export async function postVideoInference(file) {
  const formData = new FormData();
  formData.append('file', file);
  const token = import.meta.env.VITE_API_TOKEN || '';
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  const res = await fetch(`${API_BASE}/api/inference/video`, {
    method: 'POST',
    headers,
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: res.statusText }));
    throw new Error(err.error || `Video inference failed: ${res.status}`);
  }
  return res.json();
}
