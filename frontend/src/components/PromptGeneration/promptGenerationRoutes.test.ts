import {
  newGenerationParamsFromSearch,
  newPromptGenerationRoutePath,
  promptGenerationRoutePath,
} from './promptGenerationRoutes'

describe('promptGenerationRoutes', () => {
  it('encodes the generation ID as one path segment', () => {
    expect(promptGenerationRoutePath('a/b')).toBe('/datasets/generate/a%2Fb')
  })

  it('builds the new-generation path with only the given parameters', () => {
    expect(newPromptGenerationRoutePath()).toBe('/datasets/generate/new')
    expect(newPromptGenerationRoutePath({ generator: 'assert', template: 'sycophancy' }))
      .toBe('/datasets/generate/new?generator=assert&template=sycophancy')
    expect(newPromptGenerationRoutePath({ suite: 'travel', from: 'gen-1', sourceDatasetName: 'a&b' }))
      .toBe('/datasets/generate/new?suite=travel&from=gen-1&dataset_name=a%26b')
  })

  it('reads single parameters and ignores repeated or blank ones', () => {
    expect(newGenerationParamsFromSearch(new URLSearchParams(
      'generator=assert&template=a&template=b&suite=%20&from=gen-1&dataset_name=x',
    ))).toEqual({
      generator: 'assert',
      template: undefined,
      suite: undefined,
      from: 'gen-1',
      sourceDatasetName: 'x',
    })
    expect(newGenerationParamsFromSearch(new URLSearchParams('dataset_name=%20')).sourceDatasetName).toBeUndefined()
  })

  it('round-trips a dataset name exactly, so whitespace still names a different dataset', () => {
    for (const sourceDatasetName of [' returns ', 'returns ', 'returns']) {
      const search = new URL(newPromptGenerationRoutePath({ sourceDatasetName }), 'http://localhost').searchParams
      expect(newGenerationParamsFromSearch(search).sourceDatasetName).toBe(sourceDatasetName)
    }
  })
})
