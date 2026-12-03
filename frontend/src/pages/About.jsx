import { Card, Typography } from 'antd'
import PageHeader from '../components/PageHeader'
import DisclaimerBanner from '../components/DisclaimerBanner'

const { Paragraph } = Typography

export default function About() {
  return (
    <>
      <PageHeader title="About DermaCare AI" subtitle="Scan • Understand • Care" />
      <DisclaimerBanner style={{ marginBottom: 24 }} />
      <Card>
        <Paragraph>
          DermaCare AI is a hackathon project that aims to help people take a first look at
          concerns with their skin, hair and nails, and to find general self-care information and
          guidance on when to see a professional.
        </Paragraph>
        <Paragraph>
          It is a screening aid only. It does not diagnose, treat or prevent any condition, and it
          does not replace advice from a doctor or dermatologist. Seek urgent care for severe,
          rapidly changing or painful symptoms.
        </Paragraph>
        <Paragraph type="secondary" style={{ margin: 0 }}>
          Status: early development. The image analysis model has not been built yet.
        </Paragraph>
      </Card>
    </>
  )
}
