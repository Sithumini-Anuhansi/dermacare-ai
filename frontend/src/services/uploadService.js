import { request } from './apiClient'

/**
 * Sends the image to the backend for technical validation (type, size, readability, dimensions).
 * The backend expects the multipart field name "file" and does not store the image.
 * Resolves to { filename, format, dimensions: {width, height}, size_bytes, valid, message }.
 */
export function validateImage(file, { signal } = {}) {
  const form = new FormData()
  form.append('file', file)
  return request({ method: 'POST', url: '/api/upload/validate', data: form, signal })
}
