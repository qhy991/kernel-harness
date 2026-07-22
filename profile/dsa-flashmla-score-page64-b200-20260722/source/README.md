# Source provenance

Upstream: `https://github.com/sgl-project/FlashMLA`.

- base: `05e26647fe840b8baedae486c2d86d5ce4efeb7c`
- experiment: `5fa2b1f63aa74a72f2db0e3797ee0ffa867d38cd`
- readable source delta: `0001-page64-flattened-coordinate.patch`
- exact Git object: `flashmla-goal04-local.bundle`

The bundle deliberately contains only the local commit and declares the base as
a prerequisite. To reconstruct the removed task-local checkout after fetching
the upstream base:

```bash
git fetch /path/to/flashmla-goal04-local.bundle \
  refs/goal04/audit:refs/heads/goal04-page64
git switch goal04-page64
```

The temporary nested checkout was removed after the build and bundle audit so
the isolated SGLang worktree closes cleanly. The patch, bundle, build logs and
compiled artifact remain committed in Kernel-Harness.
