import { Alert } from 'antd'

export default function DisclaimerBanner({ style }) {
  return (
    <Alert
      type="info"
      showIcon
      style={style}
      title="Not a medical diagnosis"
      description="DermaCare AI offers preliminary screening and general self-care information only. It cannot diagnose conditions or replace a healthcare professional. If you are worried or symptoms get worse, seek medical advice."
    />
  )
}
