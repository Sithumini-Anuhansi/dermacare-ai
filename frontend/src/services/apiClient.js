import axios from 'axios'

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(
  /\/+$/,
  '',
)

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
})

/**
 * Normalized error for the UI.
 * kind: 'network' (server unreachable), 'timeout', 'cancelled' or 'http' (server replied with an error).
 */
export class ApiError extends Error {
  constructor(message, { kind, status = null, code = null } = {}) {
    super(message)
    this.name = 'ApiError'
    this.kind = kind
    this.status = status
    this.code = code
  }
}

// FastAPI errors are either {detail: {code, message}} (ours) or {detail: [{msg, ...}]} (its own 422s).
function messageFromDetail(detail) {
  if (!detail) return null
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) return detail.map((d) => d.msg).filter(Boolean).join('; ') || null
  return detail.message ?? null
}

export function toApiError(err) {
  if (axios.isCancel(err)) {
    return new ApiError('The request was cancelled.', { kind: 'cancelled' })
  }
  if (err.response) {
    const { status, data } = err.response
    const detail = data?.detail
    return new ApiError(messageFromDetail(detail) || `The server returned an error (${status}).`, {
      kind: 'http',
      status,
      code: detail?.code ?? null,
    })
  }
  if (err.code === 'ECONNABORTED') {
    return new ApiError('The server took too long to respond. Please try again.', {
      kind: 'timeout',
    })
  }
  return new ApiError(
    `Cannot reach the server at ${API_BASE_URL}. Make sure the backend is running and try again.`,
    { kind: 'network' },
  )
}

// Thin wrapper that always rejects with an ApiError.
export async function request(config) {
  try {
    const res = await apiClient.request(config)
    return res.data
  } catch (err) {
    throw toApiError(err)
  }
}
