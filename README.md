# TileOPs live rounds

This branch holds the data of the [Live Rounds](https://tile-ai.github.io/TileOPs.github.io/live/)
page: one published trace for each round that [topa](https://github.com/tile-ai/topa) ran.
The page reads this branch when it opens, so a push here needs no deploy of the site. A new round
shows on the page about 5 minutes after the push.

## Layout

| Path | Holds |
| --- | --- |
| `rounds/<round>-<base commit, 9 characters>.json` | one published trace, as `topa trace publish` writes it |
| `index.json` | the list of the trace files the page reads; the `Index` workflow writes it |
| `index.py` | checks each trace against [topa's format](https://github.com/tile-ai/topa/blob/main/src/topa/schemas/published-trace.v2.schema.json) and its name, and writes `index.json` |

## Add a round

```bash
topa round trace <round> -o trace.json        # the full trace; it stays on your machine
name=$(topa trace publish trace.json -o .)    # the published trace; the command prints its file name
gh api -X PUT "repos/tile-ai/TileOPs.github.io/contents/rounds/$name" \
  -f branch=traces -f message="Add ${name%.json}" -f content="$(base64 -w0 "$name")"
```

The last command makes one commit on this branch, so you do not need a clone of it. The `Index`
workflow then checks the traces and commits `index.json`.

A trace that does not fit the format, or whose file name is not its own, is left out of
`index.json`, and the workflow run fails with the reason.

## What a published trace holds

The round's phases and measurements, the model, the hardware, and the count of the agent's
thoughts and tool calls. It holds none of the agent's text except each measurement's title.
The full trace holds the agent's session; do not put it here.
