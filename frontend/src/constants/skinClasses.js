// Readable names for the 7 classes returned by POST /api/predict/skin (HAM10000 categories).
export const SKIN_CLASS_NAMES = {
  MEL: 'Melanoma',
  NV: 'Melanocytic nevus',
  BCC: 'Basal cell carcinoma',
  AKIEC: 'Actinic keratosis / intraepithelial carcinoma',
  BKL: 'Benign keratosis-like lesions',
  DF: 'Dermatofibroma',
  VASC: 'Vascular lesions',
}

// Extra context shown next to a class when it appears in the results.
export const SKIN_CLASS_NOTES = {
  AKIEC:
    'In the training data this group also includes rows labelled squamous cell carcinoma (not otherwise specified), so it is a broad category.',
}

export const getSkinClassName = (code, fallback) => SKIN_CLASS_NAMES[code] ?? fallback ?? code
