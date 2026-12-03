const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api'

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

// Shared fetch wrapper. Pass `body` as FormData for uploads (no JSON header is set then).
export async function request(path, { method = 'GET', body, headers } = {}) {
  let res
  try {
    res = await fetch(`${API_BASE}${path}`, { method, body, headers })
  } catch {
    throw new ApiError('Cannot reach the server.', 0)
  }
  if (!res.ok) {
    throw new ApiError(`Request failed (${res.status}).`, res.status)
  }
  return res.json()
}
