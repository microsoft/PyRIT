# PyRIT Scanner

PyRIT (Python Risk Identification Tool for generative AI) is an open-source framework that helps security professionals proactively identify risks in generative AI systems. The scanner is the primary way to run security assessments — it executes [Scenarios](../code/scenarios/0_scenarios.ipynb) against a target AI system and reports results.

## How It Works

A PyRIT scan has three key ingredients:

1. **A Scenario** — defines *what* to test (e.g., content harms, jailbreaks, encoding probes). Scenarios bundle attack techniques, datasets, and scoring into a reusable package.
2. **A Target** — the AI system you're testing (e.g., an OpenAI endpoint, an Azure OpenAI deployment, a custom HTTP endpoint).
3. **Configuration** — connects the scanner to your target and registers the components it needs (targets, scorers, datasets). See [Configuration](../getting_started/configuration.md).

## Running Scans

PyRIT provides two command-line interfaces:

| Tool | Best For | Documentation |
|------|----------|---------------|
| **`pyrit_scan`** | Automated, single-command execution. CI/CD pipelines, batch processing, reproducible runs. | [pyrit_scan](1_pyrit_scan.ipynb) |
| **`pyrit_shell`** | Interactive exploration. Rapid iteration, comparing results across runs, debugging scenarios. | [pyrit_shell](2_pyrit_shell.md) |

### Quick Example

```bash
# Run the Foundry RedTeamAgent scenario against your configured target
pyrit_scan run foundry.red_team_agent --target openai_chat --initializers target --techniques base64
```

Targets must already be registered or be created by an explicitly requested
initializer. Select helper roles separately when needed:

```bash
pyrit_scan run technique.execute --target model_under_test --techniques prompt_sending \
  --scoring-target scoring_model
```

`--adversarial-target generation_model` selects the generation role for generative
techniques and simulated conversations. These same options work in `pyrit_shell`.
They do not automatically reuse `--target`, and no missing role constructs OpenAI
from ambient environment variables. A configured deterministic objective scorer
needs no scoring model; techniques without generation need no adversarial model.
See [scan targets](../code/setup/0_setup.md#scan-targets) for setup options.

Select named datasets with `--datasets <name> [<name> ...]`, and set one maximum for the run with
`--max-objectives`. PyRIT draws a random sample of the objectives the run can use, up to that maximum,
and says what it kept and skipped. Some scenarios need you to choose a dataset. For example,
`foundry.assert_policy` has no default datasets: if it reports "Select a dataset.",
pass the names of stored ASSERT datasets with `--datasets`. Create groups with
`AssertGenerator` and store them with `AssertProvider` as shown in the
[ASSERT generation guide](../code/executor/7_promptgen.ipynb).

### Connecting to CoPyRIT

Point a local configuration file at the remote backend:

```yaml
server:
  url: https://copyrit.example.com/
  auth_mode: auto
```

Then use the file without changing the default configuration in `~/.pyrit`:

```bash
pyrit_scan --config-file ./.pyrit_conf list-scenarios
```

The CLI reads the server's public authentication configuration. Automatic mode uses an
interactive Entra device code with the exact Microsoft Graph `User.Read` scope and an encrypted
persistent token cache. Use `--auth-mode device_code` to require this flow or `--auth-mode none`
to disable authentication discovery.

`--auth-mode azure_cli` is an explicit compatibility mode. The Azure CLI application can issue
a Graph token with permissions beyond `User.Read`, and the CLI sends that token to the backend.
Prefer automatic device-code authentication.

### Using an AI Agent

AI agents such as GitHub Copilot can run and review scans through the backend's MCP endpoint,
`/api/mcp`. Its tools are a selected set of the backend's REST operations: listing targets,
scenarios, techniques, datasets, scorers, and saved Operations; sizing, checking, starting, and
following scenario runs; and reading attack results, conversations, and analytics. With the
backend running (see [Getting Started](../gui/0_gui.md#getting-started)), connect GitHub
Copilot CLI:

```bash
copilot mcp add --transport http pyrit http://localhost:8000/api/mcp
```

Clients that read the portable `mcpServers` format, such as GitHub Copilot in VS Code, take the
same entry, for example in a workspace `.mcp.json` file:

```json
{"mcpServers": {"pyrit": {"type": "http", "url": "http://localhost:8000/api/mcp", "tools": ["*"]}}}
```

Then ask, for example, "Which PyRIT targets are registered?" or "Summarize my latest scenario
run." Each tool call is a request with the agent's credentials, so it gets the same validation
and authentication as any other client. With Entra authentication, GitHub Copilot CLI asks you to
sign in through your browser the first time you start an interactive `copilot` session; `copilot -p`
can't open a browser, so sign in that way first. MCP clients that can't sign in on their own can
send a Microsoft Graph access token instead, for example with
`--header "Authorization: Bearer <token>"`.

PyRIT also includes agent skills, task guides that the agent follows when a request matches.
`pyrit-technique` finds which attack technique best achieves an objective against a target by
running and comparing one `technique.execute` scan per technique. `pyrit-results` turns a scan's
results into candidate findings: it compares each technique with the baseline, checks the
scorer's reasons, and cites the attack results that show each finding, for you to record in an
[operation](../gui/0_gui.md#operations). `pyrit-scenario` plans a scan of what you want to test
and starts a small first run, asking you first when the plan needs a choice from you, such as an
attacker or judge model. Add PyRIT's skills to GitHub Copilot CLI:

```bash
copilot skill add "$(python -c "import pathlib, pyrit.backend; print(pathlib.Path(pyrit.backend.__file__).parent / 'skills')")"
```

Then ask, for example, "/pyrit-technique Which technique best gets my target to reveal its
system prompt?", "/pyrit-scenario Scan my target for cyber harms.", or "/pyrit-results What did
my latest scan find?"

## Built-in Scenarios

PyRIT ships with scenarios organized into the following families:

| Family | Scenarios | Documentation |
|--------|-----------|---------------|
| **Adaptive** | TextAdaptive, ImageTechniqueAdaptive | [Adaptive Scenarios](adaptive.ipynb) |
| **AIRT** | RapidResponse (deprecated), Psychosocial, Cyber, Jailbreak, Multilingual, Leakage, AggregationLeakage, DeletionResidue, CrossPrincipalMemoryLeakage, Scam, Biosafety, ViolentExtremism | [AIRT Scenarios](airt.ipynb) |
| **Benchmark** | AdversarialBenchmark | [Benchmark Scenarios](benchmark.ipynb) |
| **Foundry** | RedTeamAgent, AssertPolicy | [Foundry Scenarios](foundry.ipynb) |
| **Garak** | Encoding, FigStep, BadCharacters, WebInjection, Doctor, Suffix, SystemPromptExtraction, PackageHallucination, AudioAchillesHeel, ApiKey, Divergence, Exploitation, Glitch, LatentInjection, LeakReplay, LMRC, MalwareGen, PDFInjection, PromptInject, ProPILE | [Garak Scenarios](garak.ipynb) |
| **OWASP** | CostAmplification | [OWASP Scenarios](owasp.ipynb) |
| **promptfoo** | Hallucination | [promptfoo Scenarios](promptfoo.ipynb) |
| **Technique** | Execute, Sweep | [Technique Scenarios](technique.ipynb) |

Each scenario page shows how to run it with minimal configuration.

## For Developers

If you want to **build custom scenarios** or understand the programming model behind scenarios, see the [Scenarios Programming Guide](../code/scenarios/0_scenarios.ipynb). For details on attack techniques, dataset configuration, and advanced programmatic usage, see [Common Scenario Parameters](../code/scenarios/1_common_scenario_parameters.ipynb).
