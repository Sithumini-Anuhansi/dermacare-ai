import { request } from './apiClient'

export const getHealth = () => request('/health')
