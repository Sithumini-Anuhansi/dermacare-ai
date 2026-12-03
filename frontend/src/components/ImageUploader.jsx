import { useEffect, useRef, useState } from 'react'
import { Alert, Button, Space, Spin, Typography, Upload } from 'antd'
import { DeleteOutlined, InboxOutlined, SwapOutlined } from '@ant-design/icons'
import {
  ALLOWED_EXTENSIONS,
  MAX_FILE_SIZE_MB,
  MIN_DIMENSION_PX,
  formatFileSize,
  validateImageFile,
} from '../utils/imageValidation'
import { colors } from '../theme'

const { Text } = Typography

/**
 * Controlled by the parent. `image` is `{ file, width, height }` or null.
 * `onChange` is only called with images that passed validation (or null on remove),
 * so a failed replacement keeps the previous valid image.
 * The image stays in browser memory only; nothing is uploaded here.
 */
export default function ImageUploader({ image, onChange, disabled }) {
  const [previewUrl, setPreviewUrl] = useState(null)
  const [error, setError] = useState(null)
  const [validating, setValidating] = useState(false)
  const latestRun = useRef(0)

  const file = image?.file ?? null

  // Create the preview URL for the current file and revoke it when the file changes or on unmount.
  useEffect(() => {
    if (!file) {
      setPreviewUrl(null)
      return undefined
    }
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const handleFile = async (f) => {
    const run = ++latestRun.current
    setError(null)
    setValidating(true)
    const result = await validateImageFile(f)
    if (run !== latestRun.current) return // a newer selection superseded this one
    setValidating(false)
    if (result.valid) {
      onChange({ file: f, width: result.width, height: result.height })
    } else {
      setError(result.error)
    }
  }

  const uploadProps = {
    accept: '.jpg,.jpeg,.png,.webp',
    multiple: false,
    showUploadList: false,
    disabled: disabled || validating,
    // Returning false stops antd from uploading; the file is handled locally.
    beforeUpload: (f) => {
      handleFile(f)
      return false
    },
  }

  const handleRemove = () => {
    latestRun.current++
    setError(null)
    setValidating(false)
    onChange(null)
  }

  return (
    <div>
      {file && previewUrl ? (
        <div>
          <div
            style={{
              border: `1px solid ${colors.border}`,
              borderRadius: 12,
              background: '#fff',
              padding: 12,
              textAlign: 'center',
            }}
          >
            <Spin spinning={validating} description="Checking image...">
              <img
                src={previewUrl}
                alt="Selected for screening"
                style={{ maxWidth: '100%', maxHeight: 360, borderRadius: 8, objectFit: 'contain' }}
              />
            </Spin>
          </div>

          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 8,
              marginTop: 12,
            }}
          >
            <div style={{ minWidth: 0, flex: '1 1 200px' }}>
              <Text strong ellipsis style={{ display: 'block' }}>
                {file.name}
              </Text>
              <Text type="secondary">
                {formatFileSize(file.size)} · {image.width} × {image.height} px
              </Text>
            </div>
            <Space wrap>
              <Upload {...uploadProps}>
                <Button icon={<SwapOutlined />} disabled={disabled || validating}>
                  Replace image
                </Button>
              </Upload>
              <Button
                danger
                icon={<DeleteOutlined />}
                onClick={handleRemove}
                disabled={disabled}
              >
                Remove
              </Button>
            </Space>
          </div>
        </div>
      ) : (
        <Spin spinning={validating} description="Checking image...">
          <Upload.Dragger {...uploadProps} style={{ padding: '12px 0' }}>
            <p className="ant-upload-drag-icon">
              <InboxOutlined style={{ color: colors.teal }} />
            </p>
            <p className="ant-upload-text">Drag and drop an image here</p>
            <p className="ant-upload-hint" style={{ marginBottom: 12 }}>
              {ALLOWED_EXTENSIONS.join(', ').toUpperCase()} · up to {MAX_FILE_SIZE_MB} MB · at
              least {MIN_DIMENSION_PX} × {MIN_DIMENSION_PX} px
            </p>
            <Button type="primary" ghost disabled={disabled || validating}>
              Browse files
            </Button>
          </Upload.Dragger>
        </Spin>
      )}

      {error && (
        <Alert
          type="error"
          showIcon
          closable={{ onClose: () => setError(null) }}
          title="Image not accepted"
          description={error}
          style={{ marginTop: 12 }}
        />
      )}

      <Text type="secondary" style={{ display: 'block', marginTop: 12, fontSize: 12 }}>
        These checks only confirm file type, size and resolution. They do not assess whether the
        photo is clear enough for screening.
      </Text>
    </div>
  )
}
