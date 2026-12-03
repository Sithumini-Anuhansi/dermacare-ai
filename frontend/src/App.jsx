import { useEffect, useState } from 'react'
import { Alert, Layout, Typography, Card, Tag, Spin } from 'antd'
import { getHealth } from './api/client'

const { Header, Content } = Layout
const { Title, Paragraph } = Typography

export default function App() {
  const [health, setHealth] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    getHealth().then(setHealth).catch((e) => setError(e.message))
  }, [])

  return (
    <Layout style={{ minHeight: '100vh' }}>
      <Header style={{ display: 'flex', alignItems: 'center' }}>
        <Title level={4} style={{ color: '#fff', margin: 0 }}>
          DermaCare AI
        </Title>
      </Header>
      <Content style={{ padding: 24, maxWidth: 800, margin: '0 auto', width: '100%' }}>
        <Alert
          type="warning"
          showIcon
          style={{ marginBottom: 16 }}
          title="Not a medical diagnosis"
          description="DermaCare AI is a preliminary screening and self-care aid. It cannot diagnose conditions. Consult a qualified healthcare professional for any health concern."
        />
        <Card title="Backend status">
          {!health && !error && <Spin />}
          {health && (
            <Tag color="green">
              {health.service}: {health.status}
            </Tag>
          )}
          {error && <Tag color="red">Backend unreachable: {error}</Tag>}
        </Card>
        <Paragraph type="secondary" style={{ marginTop: 16 }}>
          Image upload, analysis, history and reports are not implemented yet.
        </Paragraph>
      </Content>
    </Layout>
  )
}
