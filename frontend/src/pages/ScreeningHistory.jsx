import { Card, Empty } from 'antd'
import PageHeader from '../components/PageHeader'

export default function ScreeningHistory() {
  return (
    <>
      <PageHeader
        title="Screening History"
        subtitle="Your past screenings will be listed here."
      />
      <Card>
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          description="No screenings yet. History saving is not implemented in this version."
        />
      </Card>
    </>
  )
}
