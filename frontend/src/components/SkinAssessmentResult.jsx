import { useEffect, useState } from 'react'
import { Button, Card, Col, Descriptions, Progress, Row, Tag, Typography } from 'antd'
import { ReloadOutlined } from '@ant-design/icons'
import SkinSafetyWarning from './SkinSafetyWarning'
import { SKIN_CLASS_NOTES, getSkinClassName } from '../constants/skinClasses'
import { formatFileSize } from '../utils/imageValidation'
import { colors } from '../theme'

const { Title, Text, Paragraph } = Typography

const percent = (confidence) => `${(confidence * 100).toFixed(1)}%`

/**
 * Shows a real response from POST /api/predict/skin. Nothing is computed or invented here.
 *
 * Props:
 *  - result: the API response
 *  - file: the File that was analysed (used for the preview only)
 *  - assessedAt: Date the response was received
 *  - onReset: called by "Screen another image"
 */
export default function SkinAssessmentResult({ result, file, assessedAt, onReset }) {
  const [previewUrl, setPreviewUrl] = useState(null)

  useEffect(() => {
    if (!file) return undefined
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const top = result.top_predictions
  const best = result.predicted_class
  const model = result.model

  return (
    <div data-testid="skin-result">
      <Row gutter={[16, 16]}>
        <Col xs={24} md={9}>
          <Card title="Analysed image" style={{ height: '100%' }}>
            {previewUrl && (
              <img
                src={previewUrl}
                alt="Image that was analysed"
                style={{ width: '100%', maxHeight: 340, objectFit: 'contain', borderRadius: 8 }}
              />
            )}
            {file && (
              <Text type="secondary" style={{ display: 'block', marginTop: 8, wordBreak: 'break-all' }}>
                {file.name} · {formatFileSize(file.size)}
              </Text>
            )}
          </Card>
        </Col>

        <Col xs={24} md={15}>
          <Card
            title="Experimental screening result"
            extra={<Tag color="orange">Experimental</Tag>}
            style={{ height: '100%' }}
          >
            <Text type="secondary">Category the model scored highest</Text>
            <Title level={3} style={{ margin: '4px 0 0' }}>
              {getSkinClassName(best.class_code, best.label)}
            </Title>
            <Text>
              Model score: <strong>{percent(best.confidence)}</strong>
            </Text>
            <Paragraph type="secondary" style={{ margin: '8px 0 20px' }}>
              This is how strongly the model favours this category among the 7 it knows. It is{' '}
              <strong>not the probability that you have this condition</strong>, and a high score can still be
              wrong. The model always picks from these 7 categories, even for images that are not lesions.
            </Paragraph>

            <Text strong>Top three categories</Text>
            <ol style={{ listStyle: 'none', padding: 0, margin: '12px 0 0' }} aria-label="Top three categories">
              {top.map((p, i) => (
                <li key={p.class_code} style={{ marginBottom: 14 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                    <span>
                      {i + 1}. {getSkinClassName(p.class_code, p.label)}{' '}
                      <Tag style={{ marginInlineStart: 4 }}>{p.class_code}</Tag>
                    </span>
                    <Text strong>{percent(p.confidence)}</Text>
                  </div>
                  <Progress
                    percent={Number((p.confidence * 100).toFixed(1))}
                    showInfo={false}
                    strokeColor={colors.teal}
                    size="small"
                    aria-label={`Model score for ${p.class_code}`}
                  />
                  {SKIN_CLASS_NOTES[p.class_code] && (
                    <Text type="secondary" style={{ fontSize: 12 }}>
                      {SKIN_CLASS_NOTES[p.class_code]}
                    </Text>
                  )}
                </li>
              ))}
            </ol>

            <Descriptions
              size="small"
              column={{ xs: 1, sm: 2 }}
              style={{ marginTop: 16 }}
              items={[
                { key: 'date', label: 'Assessed', children: assessedAt.toLocaleString() },
                { key: 'model', label: 'Model', children: model.architecture },
                { key: 'classes', label: 'Categories', children: `${model.classes.length} lesion types` },
                ...(model.trained_epoch != null
                  ? [{ key: 'epoch', label: 'Checkpoint epoch', children: model.trained_epoch }]
                  : []),
              ]}
            />
          </Card>
        </Col>
      </Row>

      <SkinSafetyWarning style={{ marginTop: 16 }} />

      <Button icon={<ReloadOutlined />} onClick={onReset} style={{ marginTop: 16 }} block>
        Screen another image
      </Button>
    </div>
  )
}
