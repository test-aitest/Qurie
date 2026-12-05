export const SIGN_IN_HEADER = 'Qurie-Sign-In'

export function signInTarget(response: Response): string | null {
  if (response.status !== 401) return null
  const where = response.headers.get(SIGN_IN_HEADER)
  if (!where || !where.startsWith('/') || where.startsWith('//') || where.includes('\\')) return null
  return where
}

export function followSignIn(response: Response): boolean {
  const where = signInTarget(response)
  if (where) window.location.assign(where)
  return where !== null
}
