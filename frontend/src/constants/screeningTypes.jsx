import { ScanOutlined, ExperimentOutlined, HeartOutlined } from '@ant-design/icons'

// Single source of truth for the three screening categories.
export const SCREENING_TYPES = [
  {
    key: 'skin',
    label: 'Skin',
    icon: <ScanOutlined />,
    description: 'Rashes, spots, redness, dryness and other changes in the skin.',
    photoTip: 'Use natural light, keep the area in focus and include some surrounding skin.',
  },
  {
    key: 'hair',
    label: 'Hair',
    icon: <ExperimentOutlined />,
    description: 'Scalp and hair concerns such as hair loss, flaking or irritation.',
    photoTip: 'Part the hair so the scalp is visible, and avoid flash glare.',
  },
  {
    key: 'nails',
    label: 'Nails',
    icon: <HeartOutlined />,
    description: 'Changes in nail colour, shape, texture or the skin around the nail.',
    photoTip: 'Remove nail polish and photograph the nail straight on.',
  },
]

export const getScreeningType = (key) => SCREENING_TYPES.find((t) => t.key === key)

export const ACCEPTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp']
export const MAX_IMAGE_SIZE_MB = 10
