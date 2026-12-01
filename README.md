# TileOPs live rounds

This branch holds the data of the [Live Rounds](https://tile-ai.github.io/TileOPs.github.io/live/)
page: one published trace for each round that [topa](https://github.com/tile-ai/topa) ran.
Each deploy of the site collects the files under `rounds/` into the page.

## Publish a round

```bash
topa round trace <round> -o trace.json    # the full trace; it stays on your machine
topa trace publish trace.json             # clean it, commit it here, start a deploy of the site
```

`topa trace publish` adds one file, `rounds/<round>-<base commit, 9 characters>.json`, so you do
not need a clone of this branch. A round that is here already is replaced.

- **You can write to this repository.** The command commits the file here and starts a deploy.
  The page shows the round in about 3 minutes.
- **You cannot.** The command commits the file to a branch of your fork and opens a pull request
  on this branch. The page shows the round after a maintainer merges it and the daily deploy
  runs. If you have no fork, the command tells you to make one first:
  `gh repo fork tile-ai/TileOPs.github.io --clone=false`.

To see what becomes public before you publish, run `topa trace clean trace.json`.

## When the page shows a round

The site deploys when `topa trace publish` starts a deploy, each day at 04:30 Beijing time, and
after a merge to `main`. To start a deploy by hand:

```bash
gh workflow run render-benchmarks.yml -R tile-ai/TileOPs.github.io
```

The deploy leaves out a file that is not a published trace of
[topa's format](https://github.com/tile-ai/topa/blob/main/src/topa/schemas/published-trace.v2.schema.json),
or whose name is not its own, and its log gives the reason.

## What a published trace holds

The round's phases and measurements, the model, the hardware, and the count of the agent's
thoughts and tool calls. It holds none of the agent's text except each measurement's title.
The full trace holds the agent's session; do not put it here.
