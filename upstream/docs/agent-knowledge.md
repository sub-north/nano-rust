# Private semantic knowledge for independent rewriting

People need a clear graph of selectable capabilities. An implementing agent needs
more detail: typed interfaces, accepted data, defaults, automatic behavior, error
diagnostics, state changes, compatibility and performance constraints, and
unresolved questions. nanolize
keeps these as separate views of one version-bound plan.

The public graph describes scope. The private `knowledge` field in the capability
manifest holds semantic contracts and their evidence. A scope-specific knowledge
package carries those contracts into the fresh authoring context. The package
itself holds no original source. Original tests, history and verification output
remain with the understanding/verifier role; the original's source a job lends to
its author directly, read-only for each call (the capabilities the call works on,
those they depend on and the ones above them), and never through this package.

## Prepare, select and hand off

1. Pin the original repository revision. Prepare a capability manifest and, where
   a structure index was built, bind the manifest to it
   ([the structure index](structure-index.md)). Review functional ownership, the
   required core, dependencies and explicit verification checks.
2. Review the draft knowledge. Structural edges can show a dependency; they cannot
   establish a function's defaults, exception semantics or output compatibility.
   The builder records missing behavior as unknown. Supplement it with semantic
   enrichment based on reviewed documentation, interfaces and authorized
   observations. Do not copy implementation bodies into the enrichment.
3. Build the enriched manifest and plan against the same original revision. All
   capabilities in the usable core and its dependencies start selected; editable presets
   and individual choices set scope. The percentage is
   only a SOURCE + CONFIGURATION token target, measured with one frozen tokenizer.
4. Export or let the execution workflow prepare the private selected-scope
   package. Review blocking issues and mixed-scope contracts before authoring.
5. Start a new implementing context. Query the package by capability or topic.
   Preserve the global contracts and consult the complete package when a focused
   query is truncated. Freeze and run behavior/install checks through the existing
   verifier workflow.

From an installed checkout, the commands are:

```bash
nanolize knowledge-build /path/to/original \
  --capabilities /path/to/run/reviewed-capabilities.json \
  --enrichment /path/to/run/enrichment.json \
  --output /path/to/run/enriched-capabilities.json --json

nanolize plan /path/to/original \
  --capabilities /path/to/run/enriched-capabilities.json \
  --retain 50 --output /path/to/run/plan.json \
  --html /path/to/run/public-graph.html --json

nanolize knowledge-export --plan /path/to/run/plan.json \
  --output /path/to/run/private-agent-package --json

nanolize knowledge-query /path/to/run/private-agent-package \
  --capability core --query "defaults" --limit 20 --json
```

Replace `core` with an ID from the normalized capability manifest. Binding a
manifest to a structure index leaves its capability IDs as they are; use them for
enrichment and queries. Keep outputs outside the target repository, or in its excluded
private evidence directory. `knowledge-export` requires a new destination and
an existing parent directory. It refuses to overwrite an existing directory or
follow a destination symlink.

`knowledge-build` without `--enrichment` creates structural draft knowledge. It
does not execute the target, run observations, call a model or fill missing
behavior by guessing. Inspect its unknown items before execution. These commands
also do not replace the existing review status, check-scope audit, frozen baseline
or installation requirements.

For a live run, pass `enriched-capabilities.json` to `review` as usual. The service
creates the selected authoring inputs after submission. An export made for a
different selection is not a substitute for that job's fixed inputs.

## Library and enrichment format

The normalized library belongs in the manifest's top-level `knowledge` field;
the builder supplies its `capabilities_sha256` semantic binding. An enrichment
file uses the same semantic records but may be partial: only
`schema_version` is mandatory; `overview`, `source_binding`, `contracts`,
`relations` and `evidence` may be omitted. The following enrichment example assumes
a capability named `core` in a manifest that is not bound to a structure index. It does not
invent the computed hash for a complete normalized library:

```json
{
  "schema_version": 1,
  "overview": "Selected text-processing contracts, reviewed before rewriting.",
  "source_binding": {},
  "contracts": [
    {
      "id": "core.minimum",
      "capabilities": ["core"],
      "kind": "behavior",
      "status": "reviewed",
      "statement": "The minimum word count is inclusive.",
      "evidence_ids": ["review.minimum"],
      "details": {
        "inputs": ["A text value and a minimum frequency."],
        "outputs": ["A mapping of retained words to integer frequencies."],
        "defaults": ["The minimum frequency defaults to one."],
        "postconditions": ["A word with frequency equal to the minimum remains present."]
      }
    }
  ],
  "relations": [],
  "evidence": [
    {
      "id": "review.minimum",
      "kind": "review",
      "description": "Reviewed semantic statement for the synthetic word-count example; no runtime observation is claimed."
    }
  ]
}
```

| Record | Required meaning |
| --- | --- |
| `overview` | A semantic introduction to the repository and its contract boundaries. |
| `capabilities_sha256` | Builder-generated digest of the normalized capability semantic projection. It detects changed functional definitions even when source provenance and capability IDs are unchanged. |
| `source_binding` | For the knowledge of a bound manifest, copy `graph_sha256`, `content_sha256` and `git_head` from the manifest's `understanding` block (its `graph_sha256`, and `content_sha256` and `git_head` of its `source`). The library of a manifest that is not bound uses `{}`. |
| Contract `capabilities` | Known capability IDs. An empty array means a global contract that remains visible for every selected scope and focused query. |
| Contract `kind` | `interface`, `data`, `behavior`, `compatibility`, `invariant`, `example`, `acceptance` or `unknown`. |
| Contract/relationship `status` | `extracted`, `observed`, `reviewed`, `inferred` or `unknown`. The status describes the evidence origin, not a passing verification result. |
| Contract `details` | Lists of semantic text under `inputs`, `outputs`, `defaults`, `preconditions`, `postconditions`, `errors`, `state_changes`, `compatibility`, `type_annotations`, `callers`, `automatic_behavior`, `diagnostics`, `performance` and `legacy_inputs`. Omit unavailable detail rather than inventing it. |
| Relation | An `id`, capability `source` and `target`, `kind`, `status` and `evidence_ids`. Kinds are `required`, `related`, `hierarchy` and `tested_by`. |
| Evidence | An `id`, `description` and kind: `graph`, `review`, `observation` or `documentation`. Reference existing IDs from contracts and relations. |

Each record has a stable, unique ID. Keep descriptions as bounded semantic prose.
An interface name, input type or externally visible resource name can be part of
the specification; original implementation, AST dumps, source bodies and private
filesystem locations cannot. Evidence descriptions summarize the basis for a
claim; they are not a transport for raw source, test bodies or captured output.

`extracted` and `observed` records require evidence references. Use `observed` only
for an actual authorized observation. A human or agent review
can justify `reviewed` but cannot manufacture a successful test. An `acceptance`
contract describes a criterion; it does not authorize a command or become an
executable check. Likewise, `tested_by` remains candidate information and does not
create or satisfy verification coverage.

Record parameter and return annotations for all mapped interfaces under
`type_annotations`, including nonpublic interfaces whose contracts must survive.
Use `inputs`, `preconditions` and `errors` for validation and failure semantics;
`automatic_behavior` for implicit selection, registration, fallback and setup;
`diagnostics` for required outputs, warnings and logs; and `callers`/`legacy_inputs`
for supported old invocation forms and files. Describe facts as semantic prose,
not original function bodies or tests. These fields have the same payload filters
and provenance requirements as other contracts.

`performance` should name representative workloads, comparable environments,
resource constraints and owner-approved acceptance criteria when known. If those
facts or measurements are missing, record an unknown. A review or structural
edge does not establish measured performance, annotation preservation or complete
compatibility. Original fixtures and workload checks remain with the verifier.

For a bound manifest, the three binding values must match the manifest's
`understanding` block. Do not set `source_binding` to `{}` to bypass that
association. If the source changes, build the index and bind the manifest again,
and review the knowledge again.

## When capability definitions change

The library's `capabilities_sha256` binds its knowledge to the semantic capability
definitions it describes. The normalized semantic projection contains the
manifest's `name` and `goal`, plus each capability's `id`, `label`, `description`,
`parent`, `required`, `depends_on` and `features`. It does not contain file `paths`,
checks, inventory or the knowledge library itself; those have their own plan and
source bindings.

A matching source commit and the same capability IDs are insufficient if a
description, feature detail or dependency changed. `knowledge-build` rejects an
existing library whose semantic binding is stale. It does not silently rebuild
the library or migrate its manual contracts.

To recover before starting a new run:

1. Preserve the old manifest and the independent enrichment JSON as historical
   evidence. If manual records exist only inside the library, first back them up
   and extract those records for explicit review; do not replay the whole old
   library as enrichment.
2. Make a new manifest copy without its `knowledge` key. Edit and review the
   capability definitions, and refresh original source/graph provenance if those
   inputs also changed.
3. Review each manual contract and relationship against the updated definitions.
   Save the applicable, revised records as a new enrichment JSON.
4. Run `knowledge-build` with the new manifest and reviewed `--enrichment` file,
   writing a new output. Create a new plan, public selection page and private
   package from that output.

Do not replace only the old hash, or replay enrichment without reviewing its
assumptions. Rebuilding structural descriptions alone cannot establish that a
previous behavior contract still applies. Existing running jobs and frozen
checkpoints keep their original inputs.

This semantic binding complements the source binding and whole-manifest digest:
the first tracks the functional definitions, the second tracks the original's
source and the structure index it was bound to, and the last binds the complete reviewed plan input. None is a digital
signature or behavioral proof.

## Selected scope and unresolved obligations

A global contract applies to the whole selected implementation. A contract whose
capabilities are all retained belongs in its authoring package. A contract wholly
outside the chosen scope is retired, with its disposition preserved in the private
planning evidence.

A contract crossing retained and removed capabilities needs explicit adaptation.
For example, if one contract describes both prediction and optional reporting,
removing reporting must not erase its prediction requirements. Split or restate
the retained requirements in reviewed enrichment, preserve required relations,
and replan before execution. Inspect the compiled package's `blocking_issues`;
neither a query result limit nor scope filtering is permission to drop an
unresolved retained obligation. Unknown items should be investigated or explicitly
reported, not relabeled as reviewed merely to make a package appear complete.
Unknown items remain visible and do not, by themselves, block execution. Adding a
few reviewed contracts does not automatically clear the broader missing-behavior
items or certify complete specifications. Mixed contracts and required relations
crossing removed scope are different: each becomes an unknown placeholder contract
and a `blocking_issues` entry (`mixed_scope_contract`, `excluded_required_relationship`),
and the rewrite contract refuses submission until the scope or enrichment resolves it.

Knowledge scope review and test scope review are separate. A corrected semantic
contract does not adapt an original mixed test; the verifier still requires its
own reviewed retained-scope check and frozen original evidence.

## Exported package and focused queries

| File | Purpose |
| --- | --- |
| `overview.md` | Human-readable introduction, scope and knowledge limitations for the implementing agent. |
| `index.json` | Package metadata, identity, scope and bindings. |
| `capabilities.json` | The package's functional capability records. |
| `contracts.jsonl` | One semantic contract per line. |
| `relations.jsonl` | One semantic capability relation per line. |
| `evidence.jsonl` | One evidence description per line. |

The package operation is `agent_knowledge_package`. Queries support a capability
filter, text search and a result limit. They return `global_contracts` separately
from bounded matches and report truncation, so a narrow lookup cannot hide
project-wide constraints. This is focused retrieval over prepared semantic
records, not automatic behavioral inference.

New token plans also export a structured `rewrite_policy`, the frozen
`source_budget` and `requirement_evidence`. The latter lists per-capability typed
interfaces, validation, automatic behavior, diagnostics, performance and legacy
compatibility facts. `evidence_available` means there are supporting records with
provenance; `unknown` means there are none established. Both retain `verified:false`
and `complete_specification_established:false`. Some facts are not a complete
specification or a passing implementation check. Focused queries include bounded
summaries and report omitted capability summaries; the full index retains them.

The policy applies to the first implementation and every repair: minimize source
plus configuration tokens, deduplicate shared work, use appropriate vectorization,
and remove unnecessary documentation/comments while keeping the minimum needed
to avoid likely misunderstanding and legally required notices. Preserve all
selected functional contracts, automatic behavior, validation and diagnostics,
original annotations and representative performance. Legacy implementations may
be replaced after validating old files/calls, but custom configuration rules,
opcode interpreters and new DSLs for shrinking code are prohibited. The policy
is an obligation, not a claim that every item has been independently checked.
The frozen counting policy includes new or changed candidate text regardless of
document, test or binary-looking filenames. Only unchanged original exclusions
remain exempt. Renaming configuration cannot reduce its measured token cost;
unsupported new or changed binary payloads leave the measurement incomplete.

Historical LOC packages remain readable with their original budget interpretation.
They are not silently relabeled as token packages. New rewrite authoring requires
a new plan with the frozen token inventory, even when the selected scope is the
same as a historical run.

Original structural relationships explain where the requirements came from; they
do not require the author to recreate the original architecture, file layout or
class hierarchy. The new implementation may reorganize those internals while
preserving the selected public contracts and required behavior.

Read the overview and global contracts before implementing an individual module.
Use further queries or the package files when a result is truncated; the first
page is not the complete specification. Knowledge queries never read the original
source on behalf of the implementing agent.

## Public and private boundaries

The complete library stays in private manifests, plans and execution state. Public
HTML removes `knowledge`, including copies nested inside verification plans. It
retains the original `manifest_sha256`, so the selected scope remains tied to the
reviewed knowledge version without publishing its contents. Public capability
labels, descriptions and feature text still appear on the page: keep those fields
appropriate for sharing.

Do not place enriched manifest JSON, exported packages or execution logs beside
public web artifacts and upload the entire directory. Publish through the existing
public preview/report flow or share only the generated public HTML and its
intended public assets. A private knowledge package is not a public download.

Changing the library changes its manifest binding. Frozen authoring inputs and
checkpoints must remain unchanged throughout repair. Update knowledge by preparing
a new reviewed plan and run, rather than editing the inputs of an existing job.

The understanding agent may read the original to prepare these contracts. The
implementing agent must start with a fresh context and receive the selected
semantic inputs, its own generated files and, in a job, the original source files
that job lends it for the call; it never receives a test. An empty workspace does
not remove what a reused conversation remembers. The default shared filesystem is
still a workflow boundary, **not an OS-enforced one**: nothing but the runner's
contract keeps an author to the files it is lent. Heuristic source payload
detection keeps code out of the package's prose; it is no proof of full
behavioral equivalence.

Try the [small enrichment example](../examples/knowledge-demo/README.md). Token
planning uses the pinned tokenizer, whose vocabulary ships with nanolize; it needs
no network.
For execution, verification and installation, continue with
[the graph rewrite workflow](graph-rewrite.md).
