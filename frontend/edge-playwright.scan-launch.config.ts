import base from './playwright.scan-launch.config'
export default { ...base, projects: base.projects?.map((p) => ({ ...p, use: { ...p.use, channel: 'msedge' } })) }
