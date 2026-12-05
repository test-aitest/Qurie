import { describe, expect, test } from 'bun:test'
import { ACTIVE_ROBOT, robotTile } from '../src/home'

describe('the robot tiles on Home', () => {
  test('only the SO-101 is active, with its sim or USB badge', () => {
    expect(ACTIVE_ROBOT).toBe('robotstudio_so101')
    expect(robotTile('robotstudio_so101', 'SO-101', false)).toEqual({ active: true, badge: 'Sim', alt: 'SO-101 in MuJoCo' })
    expect(robotTile('robotstudio_so101', 'SO-101', true).badge).toBe('USB')
  })

  test('the other robots are shown as coming soon', () => {
    for (const [file, name] of [
      ['unitree_go2', 'Go2'],
      ['unitree_g1', 'G1'],
      ['aloha', 'ALOHA'],
    ]) {
      expect(robotTile(file, name, true)).toEqual({ active: false, badge: 'Coming soon', alt: `${name} in MuJoCo, coming soon` })
    }
  })
})
