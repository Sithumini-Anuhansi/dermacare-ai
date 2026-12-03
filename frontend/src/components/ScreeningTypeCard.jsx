import { Button, Card, Typography } from 'antd'
import { ArrowRightOutlined, CheckCircleFilled } from '@ant-design/icons'
import { colors } from '../theme'

const { Title, Paragraph } = Typography

export default function ScreeningTypeCard({ type, onStart, selected = false, showButton = true }) {
  const selectable = !showButton // selection mode: whole card acts as a radio-like option

  return (
    <Card
      hoverable
      role={selectable ? 'radio' : undefined}
      aria-checked={selectable ? selected : undefined}
      tabIndex={selectable ? 0 : undefined}
      onClick={() => onStart?.(type.key)}
      onKeyDown={(e) => {
        if (selectable && (e.key === 'Enter' || e.key === ' ')) {
          e.preventDefault()
          onStart?.(type.key)
        }
      }}
      style={{
        height: '100%',
        position: 'relative',
        borderColor: selected ? colors.teal : colors.border,
        borderWidth: 2,
        background: selected ? colors.tealLight : '#fff',
      }}
      styles={{ body: { display: 'flex', flexDirection: 'column', height: '100%' } }}
    >
      {selected && (
        <CheckCircleFilled
          aria-label="Selected"
          style={{ position: 'absolute', top: 12, right: 12, fontSize: 22, color: colors.teal }}
        />
      )}
      <div
        style={{
          width: 52,
          height: 52,
          borderRadius: 14,
          background: selected ? '#fff' : colors.tealLight,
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
