export const HELP_DEFINITIONS = {
  objectiveTarget: 'The model or endpoint you are testing. It receives prompts and returns responses.',
  agentTarget: "The model that powers the agent. A target that can't act as the agent is listed with the reason and can't be chosen. The objective target is the model or endpoint you are testing.",
  adversarialTarget: 'The model used for adversarial chat: writing attack prompts. The objective target receives the prompts being tested.',
  technique: 'A named attack setup that combines an attack algorithm with prompts, converters, and settings.',
  requestConverters: 'Transform prompts before they are sent to the target. Converters run in the order shown.',
  responseConverters: 'Transform target responses before scoring. Converters run in the order shown.',
  maxConcurrency: 'Limits how much work one scenario runs at the same time. Lower values reduce load on its targets.',
  // The numbers are the defaults of ScenarioErrorPolicy in pyrit/models/scenario_error_policy.py.
  scenarioErrorPolicy: "An error is an attack that couldn't finish, not one the target defended against. PyRIT's default limits skip a technique if over 10% of its attacks have errors, stop the run if over 20% of all its attacks do, and stop it early after 5 errors if nothing has finished.",
  maxSeedGroups: 'The most seed groups to run, drawn at random from all that this scan can use. A seed group is one objective with any prompts that go with it. Each objective can run through several techniques.',
  promptRepetitions: 'How many conversations receive the next prompt. Additional conversations copy the current history before sending.',
  privateTarget: 'Everyone can see and use a shared target. Only me keeps the target, and anything you build with it, visible and usable only by you.',
  targetAccount: "Shared targets are available to everyone; yours only to you. The icon shows the last check: a key if it worked, a lock if the credentials were rejected, an error if the target can't be used. Point to it for the reason.",
  credentialUpdates: "Whether the target's API key or request headers can be replaced later, through the API or pyrit_scan set-target-credential, without recreating it. Only you can update a private target; anyone signed in can update a shared one.",
} as const
