import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, test } from 'vitest'
import { AnswerMarkdown } from './components/answer-markdown'

afterEach(cleanup)

test('renders bounded Markdown with lists, a table, code and trusted citation buttons', () => {
  const text = [
    '# Mesure', '**Important** et *précis* avec \x60P-17\x60 [S1]',
    '', '- Premier', '- Second', '', '3. Troisième',
    '', '| Moteur | kW |', '| --- | --- |', '| Boréal | 24 |',
    '', '\x60\x60\x60python', 'value = 24', '\x60\x60\x60',
  ].join('\n')
  render(<AnswerMarkdown text={text} citation={id => id === 'S1' ? <button>Source 1</button> : undefined} />)
  expect(screen.getByRole('heading', { name: 'Mesure' })).toBeTruthy()
  expect(screen.getByText('Important').tagName).toBe('STRONG')
  expect(screen.getByText('précis').tagName).toBe('EM')
  expect(screen.getByText('P-17').tagName).toBe('CODE')
  expect(screen.getAllByRole('listitem')).toHaveLength(3)
  expect(screen.getByRole('cell', { name: '24' })).toBeTruthy()
  expect(screen.getByText('value = 24').parentElement?.tagName).toBe('PRE')
  expect(screen.getByRole('button', { name: 'Source 1' })).toBeTruthy()
})

test('treats markup, link targets and unknown citation syntax as inert text', () => {
  const rendered = render(<AnswerMarkdown text={'<img src=x onerror=alert(1)> [ouvrir](javascript:alert(1)) [S9]'} />)
  expect(rendered.container.querySelector('script, img, a, button')).toBeNull()
  expect(rendered.container.textContent).toContain('[S9]')
})
