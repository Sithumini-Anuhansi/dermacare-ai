import { Button, Card, Typography } from 'antd'
import { ArrowRightOutlined } from '@ant-design/icons'
import { colors } from '../theme'

const { Title, Paragraph } = Typography

export default function ScreeningTypeCard({ type, onStart, selected = false, showButton = true }) {
  return (
    <Card
      hoverable
      onClick={() => onStart?.(type.key)}
      style={{
        height: '100%',
        borderColor: selected ? colors.teal : colors.border,
        borderWidth: selected ? 2 : 1,
        background: selected ? colors.tealLight : '#fff',
      }}
      styles={{ body: { display: 'flex', flexDirection: 'column', height: '100%' } }}
    >
      <div
        style={{
          width: 52,
          height: 52,
          borderRadius: 14,
          background: colors.tealLight,
          color: colors.teal,
          fontSize: 26,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          marginBottom: 16,
        }}
      >
        {type.icon}
      </div>
      <Title level={4} style={{ margin: 0 }}>
        {type.label}
      </Title>
      <Paragraph type="secondary" style={{ flex: 1, margin: '8px 0 16px' }}>
        {type.description}
      </Paragraph>
      {showButton && (
        <Button
          type="primary"
          block
          icon={<ArrowRightOutlined />}
          iconPlacement="end"
          onClick={(e) => {
            e.stopPropagation()
            onStart?.(type.key)
          }}
        >
          Start Screening
        </Button>
      )}
    </Card>
  )
}
