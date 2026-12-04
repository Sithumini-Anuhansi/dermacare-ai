import { useEffect, useRef, useState } from 'react'
import { Alert, Button, Card, Col, Row, Typography } from 'antd'
import { ScanOutlined } from '@ant-design/icons'
import { useSearchParams } from 'react-router-dom'
import PageHeader from '../components/PageHeader'
import DisclaimerBanner from '../components/DisclaimerBanner'
import ScreeningTypeCard from '../components/ScreeningTypeCard'
import ImageUploader from '../components/ImageUploader'
import SelectionSummary from '../components/SelectionSummary'
import ValidationResult from '../components/ValidationResult'
import SkinAssessmentResult from '../components/SkinAssessmentResult'
import PredictionError from '../components/PredictionError'
import { SCREENING_TYPES, getScreeningType } from '../constants/screeningTypes'
import { validateImage } from '../services/uploadService'
import { predictSkin } from '../services/predictionService'

const { Text } = Typography

export default function NewScreening() {
  const [params, setParams] = useSearchParams()
  const selectedType = getScreeningType(params.get('type'))
  const isSkin = selectedType?.key === 'skin'

  // `image` is { file, width, height } and only ever holds an image that passed browser checks.
  const [image, setImage] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null) // hair/nails: backend validation payload
  const [skinResult, setSkinResult] = useState(null) // skin: { data, file, assessedAt } from /api/predict/skin
  const [error, setError] = useState(null) // ApiError

  // A ref blocks double-clicks that happen before React re-renders the disabled button.
  const inFlight = useRef(false)
  const abortRef = useRef(null)

  // Cancel a pending request if the user leaves the page.
  useEffect(() => () => abortRef.current?.abort(), [])

  const canAnalyze = Boolean(selectedType && image) && !loading

  const clearOutcome = () => {
    setResult(null)
    setSkinResult(null)
    setError(null)
  }

  const selectType = (key) => {
    if (loading) return
    setParams({ type: key }, { replace: true })
    clearOutcome()
  }

  const handleImageChange = (next) => {
    setImage(next)
    clearOutcome()
  }

  const handleAnalyze = async () => {
    if (!canAnalyze || inFlight.current) return
    inFlight.current = true
    abortRef.current = new AbortController()
    const { signal } = abortRef.current
    setLoading(true)
    clearOutcome()
    try {
      if (isSkin) {
        const data = await predictSkin(image.file, { signal })
        setSkinResult({ data, file: image.file, assessedAt: new Date() })
      } else {
        // Hair and nails have no model yet: the server only checks the image file.
        setResult(await validateImage(image.file, { signal }))
      }
    } catch (err) {
      if (err.kind !== 'cancelled') setError(err)
    } finally {
      inFlight.current = false
      setLoading(false)
    }
  }

  const handleReset = () => {
    setImage(null)
    clearOutcome()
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

      {skinResult ? (
        <>
          <Text strong style={{ display: 'block', marginBottom: 12 }}>
            2. Result
          </Text>
          <SkinAssessmentResult
            result={skinResult.data}
            file={skinResult.file}
            assessedAt={skinResult.assessedAt}
            onReset={handleReset}
          />
        </>
      ) : (
        <>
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
                  {loading ? (isSkin ? 'Analyzing image...' : 'Validating image...') : 'Analyze Image'}
                </Button>
                {loading && isSkin && (
                  <Text type="secondary" style={{ display: 'block', marginTop: 8 }} role="status">
                    The model is analysing your image. This can take a few seconds.
                  </Text>
                )}
                {isSkin && error && <PredictionError error={error} onRetry={handleAnalyze} loading={loading} />}
                {!isSkin && <ValidationResult result={result} error={error} />}
              </>
            )}
          </Card>
        </>
      )}
    </>
  )
}
