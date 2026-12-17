# Branch and verification practices

- Reuse the active branch for follow-up work on the same change. Check open pull requests and remote branches before creating another one.
- Keep one branch per independent change. Run focused checks on it. Use manual workflows for experiments instead of creating a branch to trigger CI.
- Target main for review. GitHub removes merged pull request branches automatically. Check for unmerged work before retiring a branch manually.
- Keep the desktop build independent of Python. Use verification/prepare_reference.py for comparisons and keep the exported reference untracked.
- Keep unrelated rewrite projects out of this repository.
