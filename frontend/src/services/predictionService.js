import { request } from './apiClient'

/**
 * Sends one image to the skin model. The backend expects the multipart field "file", validates the
 * image again, and does not store it.
 * Resolves to { filename, experimental, predicted_class, top_predictions, all_scores, model, disclaimer }.
 * Rejects with an ApiError (kind 'network' | 'timeout' | 'http'; code e.g. 'model_unavailable').
 */
export function predictSkin(file, { signal } = {}) {
  const form = new FormData()
  form.append('file', file)
  // Model inference on CPU can take several seconds, so allow more than the default timeout.
  return request({ method: 'POST', url: '/api/predict/skin', data: form, signal, timeout: 90000 })
}
