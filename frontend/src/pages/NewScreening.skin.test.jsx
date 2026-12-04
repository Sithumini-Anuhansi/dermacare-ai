// The API responses below are hand-written TEST FIXTURES that mimic the response shape.
// They are not model output and say nothing about the model's accuracy.
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import NewScreening from './NewScreening'
import { ApiError } from '../services/apiClient'
import { predictSkin } from '../services/predictionService'
import { validateImage } from '../services/uploadService'
import { validateImageFile } from '../utils/imageValidation'

vi.mock('../services/predictionService', () => ({ predictSkin: vi.fn() }))
vi.mock('../services/uploadService', () => ({ validateImage: vi.fn() }))
vi.mock('../utils/imageValidation', async (importOriginal) => ({
  ...(await importOriginal()),
  validateImageFile: vi.fn(),
}))

const FIXTURE = {
  filename: 'lesion.png',
  experimental: true,
  predicted_class: { class_code: 'NV', label: 'api label', confidence: 0.62 },
  top_predictions: [
    { class_code: 'NV', label: 'api label', confidence: 0.62 },
    { class_code: 'MEL', label: 'api label', confidence: 0.21 },
    { class_code: 'BKL', label: 'api label', confidence: 0.09 },
  ],
  all_scores: { MEL: 0.21, NV: 0.62, BCC: 0.02, AKIEC: 0.03, BKL: 0.09, DF: 0.01, VASC: 0.02 },
  model: { architecture: 'EfficientNet-B0', classes: ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC'], trained_epoch: 7 },
}

const httpError = (status, code, message) => new ApiError(message, { kind: 'http', status, code })

async function renderAndUpload(type = 'skin') {
  const user = userEvent.setup()
  const { container } = render(
    <MemoryRouter initialEntries={[`/screening/new?type=${type}`]}>
      <NewScreening />
    </MemoryRouter>,
  )
  const file = new File(['x'], 'lesion.png', { type: 'image/png' })
  await user.upload(container.querySelector('input[type="file"]'), file)
  await screen.findByText(/lesion\.png \(/) // summary row appears once the image is accepted
  return { user, file }
}

const analyzeButton = () => screen.getByRole('button', { name: /analyze image/i })

beforeEach(() => {
  vi.resetAllMocks()
  validateImageFile.mockResolvedValue({ valid: true, width: 300, height: 300 })
})

describe('skin prediction workflow', () => {
  it('shows the real prediction response with readable names, scores, date, model info and warnings', async () => {
    predictSkin.mockResolvedValue(FIXTURE)
    const { user, file } = await renderAndUpload()

    await user.click(analyzeButton())

    const result = await screen.findByTestId('skin-result')
    expect(predictSkin).toHaveBeenCalledTimes(1)
    expect(predictSkin.mock.calls[0][0]).toBe(file)

    const r = within(result)
    expect(r.getAllByText('Melanocytic nevus').length).toBeGreaterThan(0) // readable name, not the code alone
    expect(r.getByText(/Melanoma/)).toBeInTheDocument()
    expect(r.getByText(/Benign keratosis-like lesions/)).toBeInTheDocument()
    expect(r.getAllByText('62.0%').length).toBeGreaterThan(0)
    expect(r.getByText('21.0%')).toBeInTheDocument()
    expect(r.getByText('9.0%')).toBeInTheDocument()
    expect(r.getByText('EfficientNet-B0')).toBeInTheDocument()
    expect(r.getByText('Assessed')).toBeInTheDocument()
    expect(r.getByAltText('Image that was analysed')).toBeInTheDocument()

    // Safety wording
    expect(r.getByText(/not the probability that you have this condition/i)).toBeInTheDocument()
    expect(r.getByText(/cannot rule out skin cancer/i)).toBeInTheDocument()
    expect(r.getByText(/not a medical diagnosis/i)).toBeInTheDocument()
    expect(r.getByText(/See a doctor or dermatologist/i)).toBeInTheDocument()
    expect(screen.queryByText(/home remed/i)).not.toBeInTheDocument()
  })

  it('returns to the upload step when "Screen another image" is clicked', async () => {
    predictSkin.mockResolvedValue(FIXTURE)
    const { user } = await renderAndUpload()
    await user.click(analyzeButton())
    await user.click(await screen.findByRole('button', { name: /screen another image/i }))
    expect(screen.queryByTestId('skin-result')).not.toBeInTheDocument()
    expect(screen.getByText(/drag and drop an image here/i)).toBeInTheDocument()
  })

  it('shows a loading state and ignores repeated clicks while a request is in progress', async () => {
    let resolve
    predictSkin.mockReturnValue(new Promise((r) => (resolve = r)))
    const { user } = await renderAndUpload()

    const btn = analyzeButton()
    fireEvent.click(btn)
    fireEvent.click(btn)
    fireEvent.click(btn)

    expect(await screen.findByText(/analysing your image/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /analyzing image/i })).toBeDisabled()
    expect(predictSkin).toHaveBeenCalledTimes(1)

    resolve(FIXTURE)
    await screen.findByTestId('skin-result')
    expect(predictSkin).toHaveBeenCalledTimes(1)
    expect(user).toBeDefined()
  })

  it('rejects an invalid image in the browser and keeps Analyze disabled', async () => {
    validateImageFile.mockResolvedValue({ valid: false, error: 'This file could not be read as an image.' })
    const user = userEvent.setup()
    const { container } = render(
      <MemoryRouter initialEntries={['/screening/new?type=skin']}>
        <NewScreening />
      </MemoryRouter>,
    )
    await user.upload(container.querySelector('input[type="file"]'), new File(['x'], 'bad.jpg', { type: 'image/jpeg' }))
    expect(await screen.findByText(/could not be read as an image/i)).toBeInTheDocument()
    expect(analyzeButton()).toBeDisabled()
    expect(predictSkin).not.toHaveBeenCalled()
  })

  it('shows the backend message when the server rejects the image, and Try Again resubmits', async () => {
    predictSkin
      .mockRejectedValueOnce(httpError(422, 'invalid_image', 'The file is not a valid image or is corrupted.'))
      .mockResolvedValueOnce(FIXTURE)
    const { user } = await renderAndUpload()
    await user.click(analyzeButton())

    expect(await screen.findByText('Image rejected by the server')).toBeInTheDocument()
    expect(screen.getByText(/not a valid image or is corrupted/i)).toBeInTheDocument()
    expect(screen.queryByTestId('skin-result')).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /try again/i }))
    await screen.findByTestId('skin-result')
    expect(predictSkin).toHaveBeenCalledTimes(2)
  })

  it('shows "Server unavailable" when the backend cannot be reached', async () => {
    predictSkin.mockRejectedValue(new ApiError('Cannot reach the server at http://localhost:8000.', { kind: 'network' }))
    const { user } = await renderAndUpload()
    await user.click(analyzeButton())

    expect(await screen.findByText('Server unavailable')).toBeInTheDocument()
    expect(screen.getByText(/cannot reach the server/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /try again/i })).toBeInTheDocument()
    expect(screen.queryByTestId('skin-result')).not.toBeInTheDocument()
  })

  it('explains that analysis is unavailable when the model checkpoint is missing (503)', async () => {
    predictSkin.mockRejectedValue(
      httpError(503, 'model_unavailable', 'The skin screening model is not available on this server.'),
    )
    const { user } = await renderAndUpload()
    await user.click(analyzeButton())

    expect(await screen.findByText('Skin analysis is not available')).toBeInTheDocument()
    expect(screen.getByText(/nothing was analysed/i)).toBeInTheDocument()
    expect(screen.queryByTestId('skin-result')).not.toBeInTheDocument()
  })

  it('shows an analysis-failed message for a server prediction error (500)', async () => {
    predictSkin.mockRejectedValue(httpError(500, 'prediction_failed', 'The image could not be analysed.'))
    const { user } = await renderAndUpload()
    await user.click(analyzeButton())

    expect(await screen.findByText('Analysis failed')).toBeInTheDocument()
    expect(screen.queryByTestId('skin-result')).not.toBeInTheDocument()
  })
})

describe('hair and nails workflow is unchanged', () => {
  it.each(['hair', 'nails'])('%s uses the validation endpoint, not the skin model', async (type) => {
    validateImage.mockResolvedValue({
      filename: 'lesion.png',
      format: 'PNG',
      dimensions: { width: 300, height: 300 },
      size_bytes: 100,
      valid: true,
      message: 'ok',
    })
    const { user } = await renderAndUpload(type)
    await user.click(analyzeButton())

    await waitFor(() => expect(validateImage).toHaveBeenCalledTimes(1))
    expect(predictSkin).not.toHaveBeenCalled()
    expect(await screen.findByText('Image validated successfully')).toBeInTheDocument()
    expect(screen.queryByTestId('skin-result')).not.toBeInTheDocument()
  })
})
