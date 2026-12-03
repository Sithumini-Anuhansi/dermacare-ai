import { request } from './apiClient'

export const getHealth = () => request({ method: 'GET', url: '/api/health' })
