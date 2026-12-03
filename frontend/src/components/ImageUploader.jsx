import { useEffect, useState } from 'react'
import { Button, Typography, Upload, message } from 'antd'
import { InboxOutlined, DeleteOutlined } from '@ant-design/icons'
import { ACCEPTED_IMAGE_TYPES, MAX_IMAGE_SIZE_MB } from '../constants/screeningTypes'
import { colors } from '../theme'

const { Text } = Typography

// Controlled by the parent: `file` is a File or null, `onChange(file|null)`.
export default function ImageUploader({ file, onChange, disabled }) {
  const [previewUrl, setPreviewUrl] = useState(null)
  const [messageApi, contextHolder] = message.useMessage()

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null)
      return undefined
    }
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const beforeUpload = (f) => {
    if (!ACCEPTED_IMAGE_TYPES.includes(f.type)) {
      messageApi.error('Please upload a JPG, PNG or WebP image.')
      return Upload.LIST_IGNORE
    }
    if (f.size / 1024 / 1024 > MAX_IMAGE_SIZE_MB) {
      messageApi.error(`Image must be smaller than ${MAX_IMAGE_SIZE_MB} MB.`)
      return Upload.LIST_IGNORE
    }
    onChange(f)
    return false // keep it local; do not auto-upload
  }

  if (file && previewUrl) {
    return (
      <div>
        {contextHolder}
        <div
          style={{
            border: `1px solid ${colors.border}`,
            borderRadius: 12,
            background: '#fff',
            padding: 12,
            textAlign: 'center',
          }}
        >
          <img
            src={previewUrl}
            alt="Selected for screening"
            style={{ maxWidth: '100%', maxHeight: 360, borderRadius: 8, objectFit: 'contain' }}
          />
        </div>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 8,
            marginTop: 8,
          }}
        >
          <Text type="secondary" ellipsis style={{ flex: 1 }}>
            {file.name} ({(file.size / 1024 / 1024).toFixed(2)} MB)
          </Text>
          <Button icon={<DeleteOutlined />} onClick={() => onChange(null)} disabled={disabled}>
            Remove
          </Button>
        </div>
      </div>
    )
  }

  return (
    <>
      {contextHolder}
      <Upload.Dragger
        accept={ACCEPTED_IMAGE_TYPES.join(',')}
        multiple={false}
        maxCount={1}
        showUploadList={false}
        beforeUpload={beforeUpload}
        disabled={disabled}
      >
        <p className="ant-upload-drag-icon">
          <InboxOutlined style={{ color: colors.teal }} />
        </p>
        <p className="ant-upload-text">Click or drag an image here</p>
        <p className="ant-upload-hint">
          JPG, PNG or WebP, up to {MAX_IMAGE_SIZE_MB} MB. One image at a time.
        </p>
      </Upload.Dragger>
    </>
  )
}
