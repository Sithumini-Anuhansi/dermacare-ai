import {
  DashboardOutlined,
  CameraOutlined,
  HistoryOutlined,
  BookOutlined,
  InfoCircleOutlined,
} from '@ant-design/icons'

export const NAV_ITEMS = [
  { key: '/', label: 'Dashboard', icon: <DashboardOutlined /> },
  { key: '/screening/new', label: 'New Screening', icon: <CameraOutlined /> },
  { key: '/history', label: 'Screening History', icon: <HistoryOutlined /> },
  { key: '/self-care', label: 'Self-Care Guide', icon: <BookOutlined /> },
  { key: '/about', label: 'About', icon: <InfoCircleOutlined /> },
]
