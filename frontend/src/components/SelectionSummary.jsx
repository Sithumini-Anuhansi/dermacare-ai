import { Descriptions, Tag } from 'antd'
import { formatFileSize } from '../utils/imageValidation'

// Summary of what will be submitted, shown before the Analyze Image button.
export default function SelectionSummary({ type, image }) {
  return (
    <Descriptions
      size="small"
      column={{ xs: 1, sm: 2 }}
      bordered
      style={{ marginTop: 20 }}
      items={[
        {
          key: 'category',
          label: 'Category',
          children: type ? <Tag color="cyan">{type.label}</Tag> : 'Not selected',
        },
        {
          key: 'image',
          label: 'Image',
          children: image ? `${image.file.name} (${formatFileSize(image.file.size)})` : 'Not selected',
        },
      ]}
    />
  )
}
