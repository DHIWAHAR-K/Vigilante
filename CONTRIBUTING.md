# Phase workflow

1. Branch from current main: feat/NN-short-name. Use a separate worktree per concurrent agent. Assign one owner per directory. Only the integrator changes shared wiring.
2. Implement one checklist item at a time with tests. Review staged changes for secrets, private inputs and generated files. Use small conventional commits.
3. The integrator pushes each tested increment to its branch and opens a draft PR against main. Include the phase, commands, results and failures. No force pushes to main.
4. A reviewer reruns acceptance independently. Tick only proven boxes in ROADMAP.md in the PR and link the PR there. Phase 01 must add automated lint and offline test checks before merge.
5. Merge only after review and passing checks. Verify the remote main SHA and report it in the session. Keep model weights and datasets outside Git; record manifests, licenses and checksums instead.
