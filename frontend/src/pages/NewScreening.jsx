import { useState } from 'react'
import { Alert, Button, Card, Col, Row, Typography } from 'antd'
import { ScanOutlined } from '@ant-design/icons'
import { useSearchParams } from 'react-router-dom'
import PageHeader from '../components/PageHeader'
import DisclaimerBanner from '../components/DisclaimerBanner'
import ScreeningTypeCard from '../components/ScreeningTypeCard'
import ImageUploader from '../components/ImageUploader'
import SelectionSummary from '../components/SelectionSummary'
import { SCREENING_TYPES, getScreeningType } from '../constants/screeningTypes'
import { analyzeImage } from '../services/screeningService'

const { Text } = Typography

export default function NewScreening() {
  const [params, setParams] = useSearchParams()
  const selectedType = getScreeningType(params.get('type'))

  // `image` is { file, width, height } and only ever holds an image that passed validation.
  const [image, setImage] = useState(null)
  const [loading, setLoading] = useState(false)
  const [notice, setNotice] = useState(null)

  const canAnalyze = Boolean(selectedType && image) && !loading

  const selectType = (key) => {
    setParams({ type: key }, { replace: true })
    setNotice(null)
  }

  const handleImageChange = (next) => {
    setImage(next)
    setNotice(null)
  }

  const handleAnalyze = async () => {
    if (!canAnalyze) return
    setLoading(true)
    setNotice(null)
    try {
      await analyzeImage({ type: selectedType.key, file: image.file })
      // Result display will be added together with the real analysis backend.
      setNotice({ type: 'success', text: 'Image submitted. Result display is not built yet.' })
    } catch (err) {
      const notImplemented = err.status === 404
      setNotice({
        type: notImplemented ? 'info' : 'error',
        text: notImplemented
          ? 'Image analysis is not available yet. No model has been built, so no result can be shown. Your image was not stored.'
          : err.message,
      })
    } finally {
      setLoading(false)
    }
  }

  return (
    <>
      <PageHeader
        title="New Screening"
        subtitle="Choose what you want to screen, then upload a clear photo."
      />

      <DisclaimerBanner style={{ marginBottom: 24 }} />

      <Text strong style={{ display: 'block', marginBottom: 12 }}>
        1. Select a category
      </Text>
      <Row gutter={[16, 16]} role="radiogroup" aria-label="Screening category" style={{ marginBottom: 32 }}>
        {SCREENING_TYPES.map((type) => (
          <Col key={type.key} xs={24} md={8}>
            <ScreeningTypeCard
              type={type}
              selected={type.key === selectedType?.key}
              onStart={selectType}
              showButton={false}
            />
          </Col>
        ))}
      </Row>

      <Text strong style={{ display: 'block', marginBottom: 12 }}>
        2. Upload an image
      </Text>
      <Card>
        {!selectedType ? (
          <Alert type="warning" showIcon title="Select a category above to continue." />
        ) : (
          <>
            <Alert
              type="info"
              showIcon
              style={{ marginBottom: 16 }}
              title={`Photo tip for ${selectedType.label.toLowerCase()}`}
              description={selectedType.photoTip}
            />
            <ImageUploader image={image} onChange={handleImageChange} disabled={loading} />
            <SelectionSummary type={selectedType} image={image} />
            <Button
              type="primary"
              size="large"
              icon={<ScanOutlined />}
              disabled={!canAnalyze}
              loading={loading}
              onClick={handleAnalyze}
              style={{ marginTop: 20 }}
              block
            >
              {loading ? 'Analyzing...' : 'Analyze Image'}
            </Button>
            {notice && (
              <Alert type={notice.type} showIcon title={notice.text} style={{ marginTop: 16 }} />
            )}
          </>
        )}
      </Card>
    </>
  )
}
