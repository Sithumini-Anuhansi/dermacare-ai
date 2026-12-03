import { Alert, Descriptions, Tag } from 'antd'
import { formatFileSize } from '../utils/imageValidation'

/**
 * Shows the outcome of server-side validation.
 * `result` is the backend success payload; `error` is an ApiError. Only one is shown.
 */
export default function ValidationResult({ result, error }) {
  if (error) {
    const isNetwork = error.kind === 'network' || error.kind === 'timeout'
    return (
      <Alert
        type="error"
        showIcon
        style={{ marginTop: 16 }}
        title={isNetwork ? 'Server unavailable' : 'Image rejected by the server'}
        description={error.message}
      />
    )
  }

  if (result) {
    return (
      <Alert
        type="success"
        showIcon
        style={{ marginTop: 16 }}
        title="Image validated successfully"
        description={
          <>
            <Descriptions
              size="small"
              column={{ xs: 1, sm: 3 }}
              style={{ margin: '8px 0' }}
              items={[
                {
                  key: 'dimensions',
                  label: 'Dimensions',
                  children: `${result.dimensions.width} × ${result.dimensions.height} px`,
                },
                { key: 'format', label: 'Format', children: <Tag>{result.format}</Tag> },
                { key: 'size', label: 'Size', children: formatFileSize(result.size_bytes) },
              ]}
            />
            <div>
              The image is ready for AI screening. No analysis has been run: AI screening is not
              available yet, and this check does not assess whether the photo is clear enough.
            </div>
          </>
        }
      />
    )
  }

  return null
}
