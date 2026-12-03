export const ALLOWED_EXTENSIONS = ['jpg', 'jpeg', 'png', 'webp']
export const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/png', 'image/webp']
export const MAX_FILE_SIZE_MB = 10
export const MIN_DIMENSION_PX = 224

const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

const FORMAT_ERROR = 'Unsupported file type. Please upload a JPG, JPEG, PNG or WEBP image.'
const CORRUPT_ERROR = 'This file could not be read as an image. It may be corrupted. Please try another image.'

export function formatFileSize(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

function getExtension(name) {
  const i = name.lastIndexOf('.')
  return i === -1 ? '' : name.slice(i + 1).toLowerCase()
}

// Detects the real format from the first bytes, so a renamed file (e.g. a .txt saved as .jpg) is caught.
async function detectFormat(file) {
  const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer())
  const ascii = (from, to) => String.fromCharCode(...bytes.slice(from, to))
  if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) return 'jpeg'
  if (bytes[0] === 0x89 && ascii(1, 4) === 'PNG') return 'png'
  if (ascii(0, 4) === 'RIFF' && ascii(8, 12) === 'WEBP') return 'webp'
  return null
}

// Fully decodes the image in the browser to get its size. Fails for corrupted data.
function readDimensions(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file)
    const img = new Image()
    img.onload = () => {
      resolve({ width: img.naturalWidth, height: img.naturalHeight })
      URL.revokeObjectURL(url)
    }
    img.onerror = () => {
      reject(new Error('decode failed'))
      URL.revokeObjectURL(url)
    }
    img.src = url
  })
}

/**
 * Basic technical checks only: type, size, decodability and pixel dimensions.
 * Passing does NOT mean the image is suitable for medical assessment
 * (focus, lighting and framing are not evaluated).
 *
 * @returns {Promise<{valid: true, width: number, height: number} | {valid: false, error: string}>}
 */
export async function validateImageFile(file) {
  if (!file) return { valid: false, error: 'No file selected.' }

  if (file.size === 0) return { valid: false, error: 'The file is empty.' }
  if (file.size > MAX_FILE_SIZE_BYTES) {
    return {
      valid: false,
      error: `The file is ${formatFileSize(file.size)}. The maximum size is ${MAX_FILE_SIZE_MB} MB.`,
    }
  }

  if (!ALLOWED_EXTENSIONS.includes(getExtension(file.name)) || !ALLOWED_MIME_TYPES.includes(file.type)) {
    return { valid: false, error: FORMAT_ERROR }
  }

  let format
  try {
    format = await detectFormat(file)
  } catch {
    return { valid: false, error: CORRUPT_ERROR }
  }
  if (!format) return { valid: false, error: CORRUPT_ERROR }

  let dims
  try {
    dims = await readDimensions(file)
  } catch {
    return { valid: false, error: CORRUPT_ERROR }
  }

  if (dims.width < MIN_DIMENSION_PX || dims.height < MIN_DIMENSION_PX) {
    return {
      valid: false,
      error: `The image is ${dims.width} × ${dims.height} px. The minimum is ${MIN_DIMENSION_PX} × ${MIN_DIMENSION_PX} px.`,
    }
  }

  return { valid: true, width: dims.width, height: dims.height }
}
