import { Alert } from 'antd'

export default function SkinSafetyWarning({ style }) {
  return (
    <Alert
      type="warning"
      showIcon
      style={style}
      title="Experimental result. Not a medical diagnosis."
      description={
        <>
          <ul style={{ margin: '8px 0 0', paddingInlineStart: 20 }}>
            <li>This model is experimental and has not been clinically validated.</li>
            <li>It is not a diagnosis, and it cannot rule out skin cancer, whatever the result says.</li>
            <li>
              See a doctor or dermatologist about any lesion that is new, changing in size, shape or
              colour, bleeding, or that worries you.
            </li>
            <li>
              Get medical care promptly for rapidly changing, painful, bleeding or otherwise concerning
              symptoms. In an emergency, contact your local emergency services.
            </li>
          </ul>
        </>
      }
    />
  )
}
