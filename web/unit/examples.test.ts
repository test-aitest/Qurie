import { describe, expect, test } from 'bun:test'
import { EXAMPLES, examplesFor } from '../src/home'

describe('example requests under the home box', () => {
  test('an empty query lists every example', () => {
    expect(examplesFor('')).toEqual(EXAMPLES)
  })

  test('typing narrows the list by every word, case ignored', () => {
    expect(examplesFor('SHOULDER').map((example) => example.label)).toEqual(['Raise the cup'])
    expect(examplesFor('bag head').map((example) => example.label)).toEqual(['Raise the bag'])
  })

  test('nothing matching hides the list', () => {
    expect(examplesFor('push the box')).toEqual([])
  })

  test('the home box starts with the first example', () => {
    expect(EXAMPLES[0].text).toBe('Swing the 200 g weight up to head height 6 times a minute for an hour.')
  })
})
