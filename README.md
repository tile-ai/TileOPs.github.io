# TileOPs live rounds

This branch holds the data of the [Live Rounds](https://tile-ai.github.io/TileOPs.github.io/live/)
page: one published trace for each round that [topa](https://github.com/tile-ai/topa) ran.
Each deploy of the site collects the files under `rounds/` into the page. The site deploys
each day at 04:30 Beijing time, and when you start a deploy by hand.

## Add a round

One round is one file, `rounds/<round>-<base commit, 9 characters>.json`, and one commit.

```bash
topa round trace <round> -o trace.json        # the full trace; it stays on your machine
name=$(topa trace publish trace.json -o .)    # the published trace; the command prints its file name
gh api -X PUT "repos/tile-ai/TileOPs.github.io/contents/rounds/$name" \
  -f branch=traces -f message="Add ${name%.json}" -f content="$(base64 -w0 "$name")"
```

The last command makes the commit, so you do not need a clone of this branch.

The round shows on the page after the next deploy. To start one now:

```bash
gh workflow run render-benchmarks.yml -R tile-ai/TileOPs.github.io
```

The deploy takes about 3 minutes. It leaves out a file that is not a published trace of
[topa's format](https://github.com/tile-ai/topa/blob/main/src/topa/schemas/published-trace.v2.schema.json),
or whose name is not its own, and its log gives the reason.

## What a published trace holds

The round's phases and measurements, the model, the hardware, and the count of the agent's
thoughts and tool calls. It holds none of the agent's text except each measurement's title.
The full trace holds the agent's session; do not put it here.
