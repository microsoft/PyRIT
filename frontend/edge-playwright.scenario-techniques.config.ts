import base from './playwright.scenario-techniques.config'
export default { ...base, projects: base.projects?.map((p) => ({ ...p, use: { ...p.use, channel: 'msedge' } })) }
