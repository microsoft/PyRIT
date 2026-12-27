import base from './playwright.scenario-hierarchy.config'
export default { ...base, projects: base.projects?.map((p) => ({ ...p, use: { ...p.use, channel: 'msedge' } })) }
