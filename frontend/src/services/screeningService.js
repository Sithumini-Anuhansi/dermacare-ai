import { request } from './apiClient'

// The backend endpoints below are NOT implemented yet. Calls will fail with a 404
// until the analysis pipeline exists. The UI must handle that honestly.

export function analyzeImage({ type, file }) {
  const form = new FormData()
  form.append('type', type)
  form.append('image', file)
  return request('/screenings/analyze', { method: 'POST', body: form })
}

export const listScreenings = () => request('/screenings')
