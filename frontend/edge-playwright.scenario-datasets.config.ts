import base from './playwright.scenario-datasets.config'
export default { ...base, projects: base.projects?.map((p) => ({ ...p, use: { ...p.use, channel: 'msedge' } })) }
