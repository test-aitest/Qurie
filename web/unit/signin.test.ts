import { describe, expect, test } from 'bun:test'
import { SIGN_IN_HEADER, signInTarget } from '../src/signin'

const answer = (status: number, where?: string) => new Response(null, { status, headers: where === undefined ? {} : { [SIGN_IN_HEADER]: where } })

describe('where a refused page goes to sign in', () => {
  test('a 401 that names the sign-in page goes there', () => {
    expect(signInTarget(answer(401, '/auth/login'))).toBe('/auth/login')
  })

  test('a 401 without it stays on the page, like a stale launch link', () => {
    expect(signInTarget(answer(401))).toBeNull()
  })

  test('other answers never move the page', () => {
    expect(signInTarget(answer(200, '/auth/login'))).toBeNull()
    expect(signInTarget(answer(503, '/auth/login'))).toBeNull()
  })

  test('only a path on this site is followed', () => {
    expect(signInTarget(answer(401, 'https://elsewhere.example/login'))).toBeNull()
    expect(signInTarget(answer(401, '//elsewhere.example/login'))).toBeNull()
    expect(signInTarget(answer(401, '/\\elsewhere.example'))).toBeNull()
  })
})
