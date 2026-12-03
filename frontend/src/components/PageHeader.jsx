import { Typography } from 'antd'

const { Title, Paragraph } = Typography

export default function PageHeader({ title, subtitle, extra }) {
  return (
    <div
      style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'flex-start',
        flexWrap: 'wrap',
        gap: 12,
        marginBottom: 24,
      }}
    >
      <div style={{ flex: '1 1 320px' }}>
        <Title level={2} style={{ margin: 0 }}>
          {title}
        </Title>
        {subtitle && (
          <Paragraph type="secondary" style={{ margin: '8px 0 0', maxWidth: 680, fontSize: 16 }}>
            {subtitle}
          </Paragraph>
        )}
      </div>
      {extra}
    </div>
  )
}
