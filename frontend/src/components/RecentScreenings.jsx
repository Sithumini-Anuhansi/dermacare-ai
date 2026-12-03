import { Button, Card, Empty } from 'antd'
import { useNavigate } from 'react-router-dom'

// No history API exists yet, so this only renders the real (empty) state.
// When screenings are persisted, pass them via the `items` prop.
export default function RecentScreenings({ items = [] }) {
  const navigate = useNavigate()

  return (
    <Card title="Recent screenings">
      {items.length === 0 ? (
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          description="No screenings yet. Completed screenings will appear here."
        >
          <Button type="primary" onClick={() => navigate('/screening/new')}>
            New Screening
          </Button>
        </Empty>
      ) : null}
    </Card>
  )
}
