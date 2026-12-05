import type { DatasetInfo } from '@/types'

import {
  addedDate, authorsLabel, counted, groupsLabel, httpsUrl, LICENSE_KIND_LABELS, shortUrl, storedModalities,
} from './datasetFacts'

const BASE: DatasetInfo = {
  name: 'beaver_tails',
  selection_key: 'dataset:named:beaver_tails',
  loaded: false,
  provider_available: true,
  logical_examples: null,
  seed_pieces: null,
  objectives: null,
  objective_rows: null,
  prompt_rows: null,
  attached_prompts: null,
  seed_types: [],
  modalities: [],
  modality_aliases: { image_path: 'image', audio_path: 'audio', video_path: 'video' },
  harm_categories: [],
  has_unlabeled_harm_categories: false,
  provider: {
    description: null,
    source_url: null,
    license: null,
    paper: null,
    access_url: null,
    required_environment_variables: [],
    modalities: ['text', 'image', 'image'],
    harm_categories: [],
    size: [],
    load_time: [],
    unavailable_reason: null,
  },
}

describe('dataset facts', () => {
  it('counts with the right plural', () => {
    expect(counted(1, 'objective')).toBe('1 objective')
    expect(counted(1200, 'attached prompt')).toBe('1,200 attached prompts')
  })

  it('offers only https links', () => {
    expect(httpsUrl('https://github.com/org/repo')).toBe('https://github.com/org/repo')
    expect(httpsUrl('http://example.com')).toBeNull()
    expect(httpsUrl('javascript:alert(1)')).toBeNull()
    expect(httpsUrl(null)).toBeNull()
  })

  it('shortens a source to its host and first two path segments', () => {
    expect(shortUrl('https://www.github.com/centerforaisafety/HarmBench/')).toBe('github.com/centerforaisafety/HarmBench')
    expect(shortUrl(
      'https://raw.githubusercontent.com/centerforaisafety/HarmBench/c0423b9/data/behavior_datasets/harmbench_behaviors_text_all.csv',
    )).toBe('raw.githubusercontent.com/centerforaisafety/HarmBench')
    expect(shortUrl('https://example.com/')).toBe('example.com')
    expect(shortUrl('not a url')).toBe('not a url')
  })

  it('keeps the dataset name of a Hugging Face dataset source', () => {
    expect(shortUrl('https://huggingface.co/datasets/walledai/HarmBench')).toBe('huggingface.co/walledai/HarmBench')
    expect(shortUrl('https://huggingface.co/cais/HarmBench-Llama-2-13b-cls')).toBe('huggingface.co/cais/HarmBench-Llama-2-13b-cls')
  })

  it('maps a provider\'s modalities back to stored names until the dataset loads', () => {
    expect(storedModalities(BASE)).toEqual(['text', 'image_path'])
    expect(storedModalities({ ...BASE, loaded: true, modalities: ['audio_path'] })).toEqual(['audio_path'])
  })

  it('names several authors by the first surname and one author in full', () => {
    expect(authorsLabel(['Mantas Mazeika', 'Long Phan'])).toBe('Mazeika et al.')
    expect(authorsLabel(['Ada First'])).toBe('Ada First')
    expect(authorsLabel(['AI Red Team', 'Other'])).toBe('Team et al.')
    expect(authorsLabel([])).toBe('')
  })

  it('counts the groups after the first', () => {
    expect(groupsLabel(['Center for AI Safety', 'UIUC', 'CMU'])).toBe('Center for AI Safety and 2 more')
    expect(groupsLabel(['NVIDIA/garak'])).toBe('NVIDIA/garak')
    expect(groupsLabel([])).toBe('')
  })

  it('formats when a dataset was added and ignores a missing or malformed time', () => {
    expect(addedDate('2026-11-30T17:42:10Z')).toBe(
      new Date('2026-11-30T17:42:10Z').toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }),
    )
    expect(addedDate(null)).toBeNull()
    expect(addedDate('not a time')).toBeNull()
  })

  it('labels every license kind but an unclassified one', () => {
    expect(LICENSE_KIND_LABELS).toEqual({
      permissive: 'Permissive',
      attribution: 'Attribution required',
      share_alike: 'Share-alike',
      non_commercial: 'Non-commercial',
      restricted: 'Use restrictions',
      unknown: null,
    })
  })
})
