import { Alert, Card, Col, Row, Typography } from 'antd'
import PageHeader from '../components/PageHeader'
import { SCREENING_TYPES } from '../constants/screeningTypes'

const { Paragraph } = Typography

export default function SelfCareGuide() {
  return (
    <>
      <PageHeader
        title="Self-Care Guide"
        subtitle="General, evidence-based self-care information for skin, hair and nails."
      />
      <Alert
        type="warning"
        showIcon
        style={{ marginBottom: 24 }}
        title="Placeholder"
        description="Guide content has not been written or clinically reviewed yet. Nothing here should be used as medical advice."
      />
      <Row gutter={[16, 16]}>
        {SCREENING_TYPES.map((t) => (
          <Col key={t.key} xs={24} md={8}>
            <Card title={`${t.label} care`} style={{ height: '100%' }}>
              <Paragraph type="secondary" style={{ margin: 0 }}>
                Content coming soon.
              </Paragraph>
            </Card>
          </Col>
        ))}
      </Row>
    </>
  )
}
