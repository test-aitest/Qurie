import { describe, expect, test } from 'bun:test'
import { learnPlace, serverPlace } from '../src/format'

describe('where Qurie says the work happens', () => {
  test('on a Mac it is this Mac', () => {
    expect(serverPlace('mac')).toBe('this Mac')
    expect(learnPlace('mac', 'mac')).toBe('this Mac')
  })

  test('a served Qurie never says this Mac', () => {
    expect(serverPlace('cloud')).toBe('the Qurie server')
    expect(learnPlace('cloud', 'mac')).toBe('the Qurie server')
  })

  test('learning on the GPU says so wherever Qurie runs', () => {
    expect(learnPlace('mac', 'gpu')).toBe('a cloud GPU')
    expect(learnPlace('cloud', 'gpu')).toBe('a cloud GPU')
  })
})
