import { useEffect, useState } from 'react'
import { Col, Row, Tag, Typography } from 'antd'
import { useNavigate } from 'react-router-dom'
import PageHeader from '../components/PageHeader'
import DisclaimerBanner from '../components/DisclaimerBanner'
import ScreeningTypeCard from '../components/ScreeningTypeCard'
import RecentScreenings from '../components/RecentScreenings'
import { SCREENING_TYPES } from '../constants/screeningTypes'
import { getHealth } from '../services/healthService'

const { Title } = Typography

export default function Dashboard() {
  const navigate = useNavigate()
  const [apiOnline, setApiOnline] = useState(null)

  useEffect(() => {
    getHealth()
      .then(() => setApiOnline(true))
      .catch(() => setApiOnline(false))
  }, [])

  return (
    <>
      <PageHeader
        title="Welcome to DermaCare AI"
        subtitle="Upload a photo of your skin, hair or nails to start a preliminary screening and get general self-care guidance. Results are informational and are not a diagnosis."
        extra={
          apiOnline === null ? null : (
            <Tag color={apiOnline ? 'success' : 'error'}>
              Server {apiOnline ? 'connected' : 'unreachable'}
            </Tag>
          )
        }
      />

      <DisclaimerBanner style={{ marginBottom: 24 }} />

      <Title level={4}>Start a screening</Title>
      <Row gutter={[16, 16]} style={{ marginBottom: 32 }}>
        {SCREENING_TYPES.map((type) => (
          <Col key={type.key} xs={24} md={8}>
            <ScreeningTypeCard
              type={type}
              onStart={(key) => navigate(`/screening/new?type=${key}`)}
            />
          </Col>
        ))}
      </Row>

      <RecentScreenings />
    </>
  )
}
