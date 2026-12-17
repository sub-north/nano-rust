# Enrich a small semantic knowledge package

This example adds private semantic contracts to the existing synthetic word-count
fixture in `examples/capability_project`. It contains only enrichment data: no
external repository, copied implementation, model call, structure index or
runtime observation. The statements were reviewed against that small fixture;
`reviewed` does not mean that this demo executed a check.

Install nanolize and run the commands from the repository root. Outputs
go to a fresh temporary directory; the original fixture stays unchanged.

```bash
KNOWLEDGE_DEMO_RUN=$(mktemp -d -t nanolize-knowledge-demo.XXXXXX)

nanolize knowledge-build examples/capability_project \
  --capabilities examples/capability_project/capabilities.json \
  --enrichment examples/knowledge-demo/enrichment.json \
  --output "$KNOWLEDGE_DEMO_RUN/enriched-capabilities.json" --json

nanolize plan examples/capability_project \
  --capabilities "$KNOWLEDGE_DEMO_RUN/enriched-capabilities.json" \
  --retain 50 --output "$KNOWLEDGE_DEMO_RUN/plan.json" \
  --html "$KNOWLEDGE_DEMO_RUN/graph.html" --json

nanolize knowledge-export --plan "$KNOWLEDGE_DEMO_RUN/plan.json" \
  --output "$KNOWLEDGE_DEMO_RUN/private-package" --json

nanolize knowledge-query "$KNOWLEDGE_DEMO_RUN/private-package" \
  --capability core --query "minimum" --limit 10 --json
```

The query includes the global compatibility contract and relevant word-count
contracts. The graph contains the selectable text capabilities; its HTML does
not include the private library. The enriched manifest and exported package do,
so keep the temporary directory private rather than uploading it as a website.
The manifest hash still binds the public selection to the enriched library.

Export creates `overview.md`, `index.json`, `capabilities.json`, `contracts.jsonl`,
`relations.jsonl` and `evidence.jsonl` in a new directory. Use a different directory
if exporting again. The source target is only a goal; no code is rewritten or
size reduction demonstrated by these commands.

To inspect a smaller scope, explicitly remove the optional report:

```bash
nanolize plan examples/capability_project \
  --capabilities "$KNOWLEDGE_DEMO_RUN/enriched-capabilities.json" \
  --exclude report --retain 50 \
  --output "$KNOWLEDGE_DEMO_RUN/selected-plan.json" --json

nanolize knowledge-export --plan "$KNOWLEDGE_DEMO_RUN/selected-plan.json" \
  --output "$KNOWLEDGE_DEMO_RUN/private-selected-package" --json

nanolize knowledge-query "$KNOWLEDGE_DEMO_RUN/private-selected-package" \
  --capability core --limit 10 --json
```

The selected scope keeps counting and shared normalization. The report-specific
contracts retire with reporting; the global compatibility requirement remains.
The combined counting/normalization contract is still fully within the selected
scope. A contract spanning `core` and `report` would require explicit adaptation
before authoring the reduced scope, rather than being silently discarded.

This fixture's manifest is not bound to a structure index, so its enrichment
uses `source_binding: {}`. For a bound manifest of a real repository, preserve the
binding to its graph digest, original content digest and commit, as the manifest's
`understanding` block records them. Use the capability IDs of your own manifest
(binding leaves them as you wrote them), not the example's `core`, `shared` and
`report` IDs.

The builder generates `knowledge.capabilities_sha256` from the fixture's semantic
capability definitions. If you change a description, feature or dependency,
rebuild knowledge and review this enrichment against the new definitions before
creating a new plan. Reusing the old library or changing only its digest would
hide stale manual contracts; an unchanged source revision does not make them
current.

Structural draft knowledge and unknown items may remain alongside these reviewed
contracts. Their presence is deliberate: this example does not specify every
input type, runtime version or error condition. It does not automatically run the
fixture's checks or establish a usable live execution baseline. Continue with the
[knowledge workflow](../../docs/agent-knowledge.md) and the
[verification workflow](../../docs/graph-rewrite.md) for an actual rewrite.
