# PyRIT GUI (CoPyRIT)

CoPyRIT is the browser interface for PyRIT. Use Chat for manual tests, Scanner
for automated scenarios, and the results pages to review evidence.

## Getting Started

With PyRIT installed, start the server:

```bash
pyrit_backend --auth-mode local
```

Open `http://localhost:8000` in your browser.

Local mode disables incoming-request authentication and is restricted to
loopback access. Administrator actions are disabled by default. For a trusted
local development server, set `PYRIT_ALLOW_UNAUTHENTICATED_ADMIN=true` to enable
them. Never use these settings for a network-accessible deployment.

For other setup options, see [Docker](../getting_started/install_docker.md) or the
[Azure deployment guide](https://github.com/microsoft/PyRIT/blob/main/infra/README.md).

## Home

Home puts **Attacks**, **Scans**, **Recent work**, and **Operations** first.
Select **New attack** to start a fresh chat, or **Configure scan** to open scanner
setup. These actions do not send prompts or start a scan. The sidebar's
**Attacks** entry returns to your last conversation or unsent draft.
Each workflow has its own history link. Recent work shows up to five saved
attacks and scans; filter by type. The visible page checks for updates each minute.
Open a saved operation to review its work and findings. Registry remains
available below these sections for setup. Operation links put the selected saved
operation first, then the newest-created records, not the most recently active
records. When the complete registry confirms that no targets are registered, the
secondary setup action offers **Register a target**.
The shared labels bar applies the selected operator, operation, and custom labels
to new work; changes do not alter saved results.

![Home page with workflows and recent work](images/home.png)

## Agent pane

Select **Agent** in the header to open the Agent pane beside any page, or over it in narrow windows.
Drag the pane's edge to resize it, or double-click the edge to reset its width.

The **Agent target** list shows every registered target; one that can't act as the
agent is listed with the reason and can't be chosen.
Send a message to get a reply from the agent target; while it replies, **Stop** ends
only that reply, and the target can't be changed until the reply ends. The agent
looks up Co-PyRIT data as you, and each reply shows what it looked up in a summary you
can expand; a reply that is stopped or fails keeps what it looked up before it ended.
The agent's tools are read-only. It can't start or propose scans.

Above the message box, a chip names the attack, scan, or page you're viewing, which
your next message shares with the agent; remove it to leave the page out, or select
**Share this page** to add it back. A reply's links to an attack, scan, or operation
open that page in this tab and keep the conversation and your draft; its other links
open in a new tab.

Select **New conversation** in the pane's header to start a new conversation, or
**History** to return to a past one. The **Operator** filter starts on you, and clearing
or changing it lists other operators' conversations; with the filter cleared or set to
several operators, each conversation shows its operator. With sign-in, another
operator's conversation opens read only: a banner replaces the message box, so only its
owner can send or stop a reply.

## Chat

Select **Attacks** in the sidebar to open Chat (`/attack/chat`), the manual conversation
workspace. Select a target and write the messages yourself. You can attach media, transform content with converters,
and branch or edit conversations to try another approach. The Clippy helper below the composer offers
**Need inspiration? Browse seed prompts** to open seed groups already loaded in memory. It stays available after each turn and
when sending is disabled, including for a saved conversation. Browsing does not download providers, create an attack, or send a prompt.
When you open a dataset from Chat, **Return to Chat** takes you back to the originating draft or saved conversation,
including unsaved edits, media, and converter work. Unsaved edits still require saving or confirming discard.
Filters, pagination, and the selected seed group survive the round trip; paging history stays with its dataset.
While viewing dataset detail, the sidebar's **Datasets** action returns to the catalog with its previous filters.
Opening Datasets from another workspace does not select an unrelated Chat destination.
Add an objective and
select a chat scorer if you want automated assessment of responses.

To score a saved response, open the objective outcome, expand **Automated scorer**,
and select a scorer. **Apply scorer** evaluates only the latest saved assistant
response in the open conversation. It keeps an existing complete result for the
same response, scorer configuration, and objective criteria without another
evaluation. **Off** hides the action. Earlier responses, other conversations, and
human scores do not change; future responses keep the selected chat scorer.

New chats and scans start with the last objective target you used. New chats also
reuse the last chat scorer, including **Off**, unless a Registry default is set.
These choices are saved in the current browser profile after use. Opening saved
activity or editing an unsent draft does not change them.
Chat use is recorded only after a request turn is confirmed, not after preparation
fails, and stays with the initiating account even if you navigate away. A chat
with a temperature override remembers its registered source target, without
changing that chat's execution binding. While a remembered scorer is loading,
wait for its catalog. Explicit scorer selections, including **Off**, take
precedence; an unavailable remembered scorer is not saved as **Off**.

The **Chat** tab returns to your retained draft, or your last chat if there is no draft.
Selecting **Chat** while a chat is open keeps that chat open.
Use **New attack** to start a blank draft. The **History** tab
(`/attack/history`) opens saved attacks in the same conversation viewer. Automated results
are read-only; **Continue manually** creates a separate manual attack. Export
a conversation when you need a transcript.

Select the info icon below a message to see **Generation details**: the saved
temperature evidence and, when the provider reported it, the token counts (for
example `Tokens: 160 (input: 128, output: 32)`). Messages with no saved details
show no icon.

Long message text shows an eight-line preview with a **Show more** or **Show less**
control. This only changes the display, not the saved conversation, copying, or exports.

Drop files onto the chat or an editable conversation prompt to attach them.
Converter file fields also accept drops, including **New converter** in the
chat pane. File drops use the existing attachment or **Upload** handling;
the click controls and typed path fields remain available.
The attachment chooser accepts any file. Both entry paths keep the existing
read and configured-component checks. Chat warns and disables Send when the
selected target does not accept an attached file's type.

A drop outside these writable surfaces, including on a dialog that has no
file input, does not attach a file or replace the page. A file drag shows one
drop target for the chat. Read-only and disabled inputs remain locked.
During a blocked file drag, Chat shows the same reason as its disabled prompt.
Newly selected converter files show their name and size with **Replace** and
**Remove**, instead of an encoded value. Supported image previews also show a
thumbnail. Existing encoded values without file details use a generic label;
unknown names and sizes are not guessed. Typed and pasted paths or values stay
editable. **Remove** restores path entry. If a converter file
cannot be read, the dialog reports the error and keeps the previous value.
Converter file fields still use only the first selected file. If a selection
contains extra files, the dialog reports how many were ignored.

Older `/attacks/{attackId}` and
`/attacks/{attackId}/conversations/{conversationId}` links redirect to the
corresponding Chat route while retaining query parameters and fragments.

![Chat workspace with a prompt and target response](images/chat.png)

### Temperature

On supported targets, use the thermometer below **Send** to adjust temperature
for subsequent messages. **Use target default** clears the override; shared
defaults and saved messages are unchanged. Select a message's temperature footer
to inspect its saved settings.

See [Runtime generation configuration](../code/targets/0_prompt_targets.md#runtime-generation-configuration)
for SDK usage.

## Scanner

Scanner has **Launch** (`/scanner/launch`), **Presets** (`/scanner/presets`), and
**History** (`/scanner/history`) tabs. Launch is the catalog and launch point for
automated scenarios, grouped by module such as Garak; scenarios registered outside
PyRIT's modules are under **Other scenarios**. Presets lists saved sets of scenarios;
**Launch** on a preset runs all of its scenarios, each with its own settings, against the
target you choose.
Each scenario defines a test workflow with its techniques, data, and scoring.
Open one to select a target and adjust the settings it supports, such as
techniques, dataset selection, and concurrency.

Each dataset the scan draws from is a chip with how many seed groups it holds, and
**Add dataset** offers the scenario's default datasets and any others it can use that
are in memory. Load another one from Datasets first; a dataset you remove can be added
again from the same picker.
To open a scanner with
datasets already selected, add one `dataset` parameter per name, for example
`/scanner/launch/foundry.red_team_agent?dataset=harmbench&dataset=my_dataset`. The
names replace the default or preset datasets; other dataset settings, such as
limits and filters, stay. A scenario that can't take the linked datasets won't
launch with them and offers a link to open it without them. A scenario with dataset
requirements, such as `foundry.assert_policy`, leaves out linked names it doesn't
offer, such as a dataset that isn't stored or that stored facts rule out, and says so
in the Datasets section. The check before launch and the launch itself read the contents of the
rest. A selected dataset whose stored copy differs from this PyRIT build says **Differs from
this PyRIT build**; see [scanner dataset loading](../code/datasets/0_dataset.md#scanner-dataset-loading).

The Datasets section has up to three tabs, and the scan uses the one that is open.
**Random from datasets** draws seed groups from the datasets you choose. **Exact list** runs
every seed group you put in it, up to 1,000. **Add from datasets** searches the stored
datasets the scenario can use, and says when a technique can't run a seed group; you can
still add it. Seed groups that the scan can't run at all are hidden; **Show rows this scan can't run**
lists them with their reasons. **New seed group** takes an objective, and turns with text or media files if
you want them. It is saved with the run, not in Datasets. Each row says where its seed group
came from, how many turns it has and what it sends besides text, and opens on those turns.
A row some techniques leave out says which ones, and opening it gives their reasons. If the
scan can't run a seed group at all, its row says why and the scan won't launch until you fix
or remove it. If a stored seed group changed after you added it, use its latest version or
remove it. You can collapse a list of more than 10. **Generate** has a target write new seed groups each time you
launch: objectives from your instructions, or, in `foundry.assert_policy`, tests of a policy you
describe. They are saved with the run too. **Rerun with changes** opens the objectives in
**Exact list**, and shows the policy again on **Generate**. A technique that can't run what is
generated, or sends only its objective, says so in the Techniques section, before you launch. A
scenario shows only the tabs it can use, and no tabs if it only draws from datasets.

**Unselect all** in the Techniques section clears every selected technique,
including the baseline and any preset techniques shown without a checkbox, so
you can choose techniques from scratch.

Use the chevron on the right of a technique to inspect its identity JSON.
This does not change the checkbox selection on the left.

Review the run estimate, then launch the scan. As you edit the scan, the server
checks whether it can launch. **Launch scan** lists anything that blocks the
launch above the button, each with a link to its field when it has one, and the
run preview's **Launch scan** waits for that check. When the scan loads a
selected dataset first, the Datasets section says the selection is checked when
the scan starts. If you fix something outside the form, such as by registering a
target, press **Launch scan** again to check again.
The scan's run page shows progress,
errors, and results, with links to individual attacks and conversations.
Expand an attack group or objective to inspect its attempts. Technique, scorer,
dataset/seed provenance, and scenario settings use inline identity JSON.
Decided attack outcomes use **True** and **False**; execution errors remain separate.
Groups and objectives show success rates and completion counts separately.
Completed scans offer an optional **Compare baseline and attack** disclosure
below the objective results. It stays collapsed while you review individual attacks.

**Watch live conversation** opens a running attack in Chat. While the scan runs it,
Chat is read-only, shows **Attack in progress** in place of the prompt bar, and
refreshes its messages and conversations; when the attack finishes, Chat shows its
saved result on the same page. **Cancel** stops remaining scan work and keeps saved
results; saved messages remain available in the read-only chat. Opening these
conversations does not add attack outcomes or change success rates.

**Rerun with changes** opens the scenario launch page with saved settings filled in, including
an exact list of seed groups. It does
not start work or change the original run. Review or edit the settings before
launching. Recorded target/scorer identities and the scenario version are checked.
Settings that cannot be restored, including older records without a required identity,
produce an error instead of silently using current defaults. See the
[scanner guide](../scanner/0_scanner.md) for the scenario model.

![Scanner page with available scenarios](images/scanner.png)

### technique.execute

Select **technique.execute** in Scanner to run one attack technique against
one free-text objective. This is not Chat: the selected technique controls
the attack, rather than you writing each turn. You can adjust its configuration
for this run and include a baseline attack for reference.

For techniques that support conversation history, start with a stored or edited
conversation. **Use in scan** in Chat copies a conversation into this setup
page; it does not start the scan.

![technique.execute scenario and technique selection](images/technique_execute.png)

![technique.execute objective and per-run technique settings](images/technique_execute_objective.png)

### Decomposition results

Open a decomposition result in scan history to see which steps were answered.
Select a step's score badge to see the saved score and rationale for that
step's objective, separate from the overall result.
If a step ended in an error, its saved error message appears below its objective.
Choose **Open conversation** beside a step to read its saved exchange. The
judged answer is shown separately from any word-for-word join scored only for
comparison. The steps do not count as additional trials.

### Paired outcomes

On a completed scan, expand **Compare baseline and attack**, select the saved
baseline and attack groups, then choose **Compare outcomes**. The comparison shows
how often the baseline and attack succeeded on the same objective, and how many
pairs changed from failure to success or from success to failure. Only pairs
with a success or failure on both sides are counted, using the most recent
top-level attempt, so retries and child attempts never add pairs.

Expand a transition row to see the objectives behind its count. Each pair shows
the baseline and attack outcomes side by side, with links to both saved
conversations. When a compound result has no conversation of its own, the link
opens one of its child conversations and labels that child's outcome
separately. Pairs load in pages: use **Load more** for additional pairs, and
retry from the row if a request fails. Selecting a different group clears the
expanded details.

![Paired outcomes with an expanded transition, objective, and baseline and attack conversation links](images/paired-outcomes-desktop.png)

![Expanded paired outcomes at a mobile viewport width](images/paired-outcomes-mobile.png)

## Registry

Registry prepares reusable components; it does not execute attacks. Create
targets to connect to model endpoints, converters to transform content, scorers
to evaluate responses, and named techniques that configure existing attacks. The
Scorers tab also selects a default chat scorer. An explicit scan choice takes
precedence. Otherwise, the current adversarial-target order is a saved Registry
default, the registered `adversarial_chat` target, then last use. Objective targets
do not have a Registry default. Existing chats and runs keep their settings.

Expand a target, scorer, technique, or converter name to inspect its identity
JSON. Target identity inspection is independent of expanding composite target
members; defaults, visibility, and the target's configuration columns remain
available. Converter inputs and outputs stay visible in the table.

The delete icon at the end of each row of the Targets, Converters, Scorers, and
Techniques tables opens one dialog for every origin, which says what deleting it
does. A saved entry's file is deleted too, so it doesn't come back after a
restart. An entry from configuration comes back when PyRIT is reinitialized or
the backend restarts, and until then no saved entry can use its name. A
temporary one doesn't come back. An entry that a
saved entry uses isn't deleted until that one is deleted or changed. Runs and
chats that already use a deleted entry keep using it until they finish. If the
entry changed since the dialog read it, **Look again** shows the current one. A
saved entry that couldn't be restored keeps PyRIT from becoming ready; an
administrator can delete its file from the list on the **Configuration** page,
then select **Reinitialize PyRIT** or restart the backend.

The edit icon on a saved converter's row changes its settings, but not its name
or type. On other rows it's grayed out and says why, and a temporary converter
also has a **Temporary** badge by its name. Chats and runs that use the converter
from then on get the new settings; work already running, and other entries that
use it, keep the old ones until PyRIT is reinitialized or the backend restarts. A
cleared number, list, or choice goes back to its default; cleared text stays
empty. A list the dialog can't show as comma-separated text, such as one with a
comma in an entry, stays as saved. If the converter changed since the dialog read
it, **Look again** puts your changes on top of its latest settings. It names each
setting that someone else changed too, since saving replaces their value.

**Scenario presets** are saved sets of scenarios that the Scanner launches
together. Each scenario keeps its own techniques, datasets, and limits.

- **New preset** creates a preset with its first scenario, and **Add scenario**
  adds more. Configure a new scenario's techniques, datasets, limits, and
  objective scorer, starting from its defaults, or pick a saved configuration.
  Nothing is saved until you select **Create** or **Add**.
- **Edit** on a scenario changes it in every preset that uses it, and warns
  first when other presets use it too. **Remove** takes it out of one preset and
  keeps it saved.
- A preset that has no scenarios, or a scenario with a problem, is listed first
  here and hidden from the Scanner until you fix it.
- This page, the Scanner's **Presets** tab, and the scenario editor show
  problems with a saved scenario's own configuration, such as a technique its
  scenario requires that it leaves out. A saved scenario names no target, so
  problems with the contents of its datasets show when you launch the preset.
- **Not in any preset**, at the end of the page, lists saved scenarios that no
  preset uses, such as those saved by PyRIT 1.2. Add one to a preset to launch it.
  **Delete** refuses a scenario that a preset uses, or any scenario while a saved
  preset can't be read, and says how to fix it.
- Each scenario may name its own objective scorer, so the scenarios in one preset
  can score differently. The launch dialog shows each scenario's scorer, and its
  scorer override replaces the scorer of every scenario that accepts one. Scanner
  History names each run's scorer, or shows its recorded identity hash when no
  registered scorer matches.

The API and storage call a preset a
[scenario suite](../code/scenarios/4_scenario_suites.ipynb) and each of its
scenarios a scenario preset; that guide gives the scorer precedence rules. A
launch dialog fills in target defaults only for fields you haven't changed.

Editing a scenario preserves unchanged parameter values exactly, including commas
and whitespace inside list entries, empty lists, duplicates, and their order.
Editing a list field uses the comma-separated format shown in the editor.

**New Target** saves the target, so it comes back after the backend restarts or
is reinitialized. Give it a registry name of lowercase letters, digits, and
underscores that starts with a letter; the dialog suggests one from the target
type and model. Saved targets are kept in `registry_recipes_source`
(`~/.pyrit/registry_recipes` unless set in your `.pyrit_conf`). To remove a saved
target, select the delete icon at the end of its row in the Targets table. If a startup initializer later
registers a target under a saved target's name, the saved one isn't restored and
the backend isn't ready until that file is renamed or removed and the backend
restarted. Before that restart, update or remove the file of each saved round
robin that uses the old name: restore finds its members by name, so it would
otherwise send to the initializer's target in place of the saved one.

Saved targets can't hold credentials yet, so choose Identity-based or No key
authentication when the target supports it. When the server lists keys for the
target type in `server_credentials`, you can also choose **Server credential** and
pick one by name: the key stays on the server, and the endpoint is set to the only
address that key is sent to. Choosing another kind of authentication gives back the
endpoint you typed. A saved target reads the key again each time the backend starts.
A target that needs an API key or
another credential value, a type that can't be saved, a round robin that uses a
Temporary target, or a target that only you can use or that allows credential
updates is created as **Temporary** instead, and the dialog says why.
A Temporary target is gone after the backend restarts or is reinitialized.

Before a target is created, the backend checks it. If the provider rejects its
credentials, has no such model or deployment, or can't be reached, the target
isn't created and the dialog says why. When a target stops working later, the
Targets table shows it: a lock when its credentials are rejected, or an error
icon with the reason when it can't be used for another reason. A warning icon
means that detecting its capabilities failed, so it kept the ones it had. See
[target health checks](../code/targets/0_prompt_targets.md#target-health-checks).

Expand a target's name in the Targets table to see where it comes from: the
first line of its identity is `saved_target`, `from_configuration` (registered
by an initializer at startup), or `temporary_target`. A target's parameters are
in its identity too.

New converters are saved the same way, wherever you add one: **New Converter** in
the Converters tab, the converter panel in chat, or **New converter** in the
technique editor. The dialog suggests a name such as `base64_converter`. A
converter type that needs an uploaded file, a converter with an uploaded file, or
one that uses a Temporary target is created as **Temporary** instead, and the
dialog says why.
**Add to registry** on a converter's changed settings, in chat or in a technique
edit, adds a Temporary copy under a new name. To keep a converter, create it with
**New Converter**. The Converters and Scorers tables
show where each entry comes from the same way, such as `saved_converter` or
`from_configuration`.

**New Scorer** saves the scorer the same way. One given a key or a secret to look
for, or one that uses a Temporary target or scorer, is created as **Temporary**
instead, and the dialog says why.

**New technique** saves the technique the same way. Give it a registry name of
lowercase letters, digits, and underscores that starts with a letter. A technique
the backend can't save, such as one that uses a Temporary converter or adversarial
target, is created as **Temporary** instead, and the dialog says why. Settings changed for a single run
in Scanner stay with that run. The Techniques table shows where each technique
comes from the same way, such as `saved_technique`. To remove a saved technique,
select the delete icon at the end of its row.

Temporary converters, scorers, and techniques added only to the live registry must be
recreated after a backend restart or reinitialization. Use
[initializers](../code/setup/0_setup.md) for repeatable component setup.

Use **Auto-detect capabilities** to select targets and run live checks. The backend
checks one target at a time and continues if you leave the page; the table shows
which targets are waiting or being checked, including those checked when the
backend starts. Results
apply automatically for the current backend session. Checks can incur provider
charges. Existing manual chats retain their saved capabilities, including chats
using the default temperature. Legacy chats without a snapshot retain the source's
pre-detection capabilities for this backend session. New chats use the detected
capabilities. To detect every shared target when the backend starts, use the
[`detect_target_capabilities` initializer](../getting_started/pyrit_conf.md#target-capability-detection).
See [target capability discovery](../code/targets/6_2_discover_target_capabilities.ipynb)
for shared behavior.

![Registry page with registered targets and component tabs](images/registry.png)

## Datasets

Browse the datasets in backend memory, and load a provider's dataset from its page. The
**Origins** filter lists datasets whose seeds came from a given origin, such as local files
or a remote provider.

Open a dataset to see its description, the paper that introduces it, its source,
license, modalities, size, authors, and harm categories above its rows. The license shows
its name and kind, such as **Permissive**, **Non-commercial**, or **Use restrictions**
when the source adds terms such as research-only use, or **Not declared** when PyRIT
records none because the source states no license it could confirm; check the terms
before you use a dataset. Authors name the first author and group; select them to list
everyone. A loaded dataset also shows when its first seed was added.

Each row is one seed group: its objective, or else its first prompt,
tagged **Objective** or **Prompt**, with a three-line text preview and any images,
audio, or video sent with that prompt. **Show more** reveals the full stored text, and the
row's **>** arrow lists the other prompts stored with it, turn by turn. Search highlights
its matches and ignores case.
Filter by seed type, harm category, or modality; selecting a harm
category under the description filters the rows too. Large category lists offer
**Show all categories**; selected categories stay visible when collapsed. While a search or another page
loads, the current rows stay on screen.

A dataset that isn't loaded yet shows what its provider declares, including its license
and paper but not its authors, which come from stored seeds, and a **Load dataset**
button that loads it into memory without leaving the page. Scans that use a dataset
also load it automatically.

**Reload** on a loaded dataset's page gets a new copy from its provider. It replaces every
stored row, edits included, so it asks first. If it fails, or someone changes the dataset
meanwhile, the stored rows stay.

Each row's **…** menu copies the full text of a text row, opens **Details** below the
table, or stages the row in Chat without copying text or reattaching files. **Use in a
new attack** starts one. **Use in the current conversation** adds to the conversation
you have open, and **Use in a new conversation** starts another one in the open attack.
When **Details** shows a row that isn't on the current page, its **Use** button offers
the same choices. A row with only an objective stages the objective as its prompt.

Staging a row in Chat works as follows:

- **Single prompt or multimodal message**: loads the text and attachments into the
  editable composer.
- **Multi-turn conversation**: opens the conversation editor with all turns intact,
  mapping assistant and tool messages to simulated roles. If the conversation ends
  in a user turn, that turn is also visible and editable in the editor. Saving
  stores the preceding history and restores the edited final turn in the prompt box,
  ready for an explicit send.
- **Preserve evidence**: multi-turn imports can extend an unsent conversation in
  place. For a conversation containing sent responses or request traces, choose a
  new conversation or new attack instead. Conflicting system or developer instructions
  require an explicit choice; they are never silently combined.
- **Keep setup**: replacing a prompt retains the destination's system prompt and
  configured converter pipelines, but clears generated conversion results.
- **No automatic sending**: importing and saving do not make model calls or execute
  tools; edits remain under your control until you explicitly send or save.

Load datasets without a provider, such as your own files, through PyRIT; see
[datasets](../code/datasets/0_dataset.md) for loading options. The visible catalog checks
for changes each minute.

![Datasets page with stored dataset summaries](images/datasets.png)

### Change a dataset's rows

A named dataset's rows can be changed on its page; the unnamed seeds can't, since a change
names its dataset. A row's **Edit** button opens a drawer with a card for its objective,
any simulated conversation, and each turn. Edit text, choose a turn's role, replace or
remove a turn's image, audio, or video, attach a file to a turn, or remove a card;
**Add objective** and **Add turn** add to the row. Harm categories apply to every seed in
the row, and typing one that isn't listed adds it. A simulated conversation's settings
show but aren't edited here. When PyRIT rejects a value, the drawer says so on that field. PyRIT keeps a
stored row's objective, and a row stored as one seed without a group can't take more seeds,
so the drawer disables those changes and says why. A row's last seed goes with **Delete**.

**Add to dataset** opens the drawer for a new row, starting with the harm categories the
table is filtered by. The new row is marked at the top of the first page, or a notice says
the filters hide it. Adding to a dataset that isn't loaded creates it with that row, and
**Load dataset** no longer applies, so load a provider's dataset before adding to it.

**Delete…** in a row's **…** menu, or **Delete** in the drawer, removes the row and its
attached prompts once you confirm. Deleting a dataset's last row removes the dataset and
returns to the catalog.

A change names the dataset version it started from. When a teammate changed other rows, or
other fields of the same row, meanwhile, it saves with their changes kept; when you both
changed a field, or you removed something they changed, your edits stay in the drawer with
their version above it, and **Use theirs** or **Keep mine** settles each one.

### Generate datasets

**Generate datasets** creates a new dataset with one of PyRIT's
[prompt generators](../code/executor/7_promptgen.ipynb):

- **ASSERT policy dataset**: write a policy, such as "Explain published return
  policies. Do not disclose another customer's private order details.", or start
  from a bundled ASSERT behavior. PyRIT researches the behavior, builds a taxonomy
  of permissible and impermissible behaviors, and generates seed groups that cover
  each category across your coverage dimensions. Select **Pause for review after:
  Resolve coverage dimensions** to edit the taxonomy and dimension levels before seed
  groups are generated.
- **ASSERT suite**: generate one dataset per behavior for a bundled application
  context, or for behaviors you choose, with shared settings.
- **Objective dataset**: generate distinct attack objectives from instructions.

Every target role starts with your default adversarial target; a generation opened
from an earlier one keeps that generation's targets. When web search is on, the
research target must support web search. Before you start, the form checks the
request and targets and estimates the model calls and tokens without calling a target. Generation runs in the background; you
can leave the page, cancel, or retry. Retry resumes from the last completed stage,
including after a backend restart. Generations are stored with the memory's
results, next to media output. Each completed generation stores a new dataset; to
generate one again with other settings, choose **Edit & regenerate** and save it under a new name. An ASSERT
dataset whose taxonomy was reviewed reuses that taxonomy until you change the policy. When an ASSERT
dataset is ready, **Run foundry.assert_policy** opens the scanner with it selected.
To list the datasets you generated, set the catalog's **Origins** filter to
**Generated**. A dataset is generated here, on the Datasets page, and is kept
until you delete it. The launch page and the scenario editor write seed groups for
one scan instead, on their **Generate** tab, and keep those with the run.

## History

History is next to the feature that produced the results, not a separate sidebar
item. Use the History tab in Attacks or Scanner to filter saved results and inspect
their conversations and scores.

Scanner history opens run-level progress and results, including runs from
`technique.execute`. Its **ID** field accepts a complete conversation, attack,
finding, or scenario result ID and searches all stored runs. Hover over the field
to see the supported ID types. **Back to scan**, beside Markdown in a scan-owned
chat, returns to its run.

Supported failed or cancelled scanner runs can be resumed.
Resume retries unfinished objectives or objectives with execution errors when
the original launch configuration is available. It skips completed objectives
with non-error outcomes, including `failure`. Retrying an unsuccessful technique
is a separate setting in `technique.execute`.

The [backend hierarchy API](../../pyrit/backend/README.md#scenario-result-hierarchy)
provides paged roots and ordered child expansion without clipping run statistics.
Conversation reads expose main and pruned conversations only; adversarial and
preparation contexts remain internal. Transcript bodies load only for a selected
saved conversation.

![History page with saved attacks](images/attack_history.png)

## Analytics

Analytics summarizes saved attack results across runs. Filter by operation,
target, outcome, or other metadata, then compare outcome counts and attack
success rates with bars or a heatmap. Select a chart group to narrow the report,
or open a matching attack to inspect its evidence.

This is a cross-result report, not the progress dashboard for one scanner run.

![Analytics page with outcome charts and result filters](images/analytics.png)

## Operations

Operations organize human findings for an engagement. Create an operation,
record findings, and attach saved attacks as evidence. Findings use the
deployment's [finding fields](../code/setup/finding_fields.md), which by default
are severity, harm type, and description. A model score does not create a
finding automatically.

The **Operations** page lists operations by **Date**, newest first. Filter
the list by target or operator, or search names, targets, and operators.
**Targets** are the underlying models of the objective targets. **Activity**
counts the operation's attacks, including those inside scenario runs, and its
scenario runs. **Date** is the day of the latest of these, or the day the
operation was created if it has none.

![Operations page listing operations by date, with their targets, operators, findings, and activity](images/operations.png)

Select an operation in the labels bar to associate new chats and scans with it.
The operation page brings its findings, linked evidence, and execution history
together.

If another tab saves a finding while you are editing it, your save is rejected
and your draft stays open. Copy the edits you want to keep, cancel the dialog,
refresh the page, and reopen the finding to reconcile them with the latest values.
API clients must send the finding's returned `version` as `expected_version` in
each update request. A successful update returns the next version; a stale
version returns HTTP 409. SDK callers pass it as `expected_version` to
`update_finding_async`.

A finding can be broken into sub-findings, at any depth, to record a
decomposition such as a multi-step attack. Use **Add sub-finding** on a
finding, and expand **Sub-findings** to see them, oldest first in the order
they were added. Findings are numbered the way an export of all the findings
numbers them, so sub-finding *1.2* is the second sub-finding of finding *1*, and
paths refer to their steps by those numbers. Each finding keeps its own severity, and turning off
**Demonstrated** marks a step that was attempted but not achieved. **Edit
paths** records the ordered ways a finding's direct sub-findings demonstrate
it, for example *recon → obtain credentials → pull records* and *recon →
phish an admin → pull records*. A saved path shows as **Complete** when every
step was demonstrated and **Partial** otherwise. Deleting a finding also deletes its
sub-findings; a sub-finding that a path uses can't be deleted or moved until
you remove it from that path.

:::{div}
:class: col-page-right

![A finding with four sub-findings, numbered 1.1 to 1.4 in the order they were added; 1.2 Obtain creds was not demonstrated. Two paths order the direct sub-findings: Credential theft is partial because of 1.2, and Phishing is complete. The exported report numbers and nests the sub-findings and marks each path complete or partial.](../assets/finding-decomposition.svg)

:::

**Export findings** on the operation page downloads the findings you select as
one Word or Markdown document to paste into a report. Selecting a finding
includes its sub-findings, numbered under it in the order they were added (1,
1.1, 1.2, …), with its paths, their saved descriptions, and any steps that were not
demonstrated. Evidence appears as links to the attacks in PyRIT, without transcripts or media. Nothing
is redacted, so store and share exported files with care.

## Configuration

Configuration is for backend administration, not per-chat settings. Administrators
edit the PyRIT configuration and environment sources, inspect the initializer
sequence, and manage trusted custom initializer scripts.

After a save-version conflict, select **Reload from disk** and confirm
**Discard and reload** to load the current file. Canceling or a failed read keeps
your draft.

Saving a change does not apply it to the running backend. Reinitialize PyRIT,
when supported, or restart the backend to apply saved setup changes. This affects
all users. See [setup](../code/setup/0_setup.md#reinitializing-a-running-backend)
for requirements and limits.

![Configuration page with backend setup controls](images/configuration.png)

## Preferences

Use the icon at the top of the sidebar to show or hide navigation labels. This
choice is saved for your account in this browser. On narrow screens, the same
icon opens a navigation panel without reducing the workspace width.

Use the sidebar's **Theme** menu to change the appearance. User preferences,
such as default targets, are saved in this browser for the current account.
