import { Alert, Button } from 'antd'
import { ReloadOutlined } from '@ant-design/icons'

// Maps an ApiError from the prediction endpoint to a clear message. No result is ever shown for an error.
function describe(error) {
  if (error.kind === 'network' || error.kind === 'timeout') {
    return { title: 'Server unavailable', text: error.message }
  }
  if (error.status === 503 || error.code === 'model_unavailable') {
    return {
      title: 'Skin analysis is not available',
      text: 'The screening model has not been set up on the server, so nothing was analysed. No result can be shown.',
    }
  }
  if (error.status >= 500) {
    return {
      title: 'Analysis failed',
      text: 'The server could not analyse this image. Please try again, or use a different image.',
    }
  }
  return {
    title: 'Image rejected by the server',
    text: `${error.message} Replace the image above, then try again.`,
  }
}

export default function PredictionError({ error, onRetry, loading }) {
  const { title, text } = describe(error)
  return (
    <Alert
      type="error"
      showIcon
      style={{ marginTop: 16 }}
      title={title}
      description={text}
      action={
        <Button size="small" icon={<ReloadOutlined />} onClick={onRetry} disabled={loading}>
          Try Again
        </Button>
      }
    />
  )
}
