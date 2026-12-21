# Curation drops good photos as "duplicates"

Status: open, to be taken up later. Found 2026-12-18 while testing curation.

## What happened

Curating a 7-photo test folder gave 4 picks and 3 discards. Two nearly identical
three-person shots were **both** discarded, although one of them should have been kept.

Photos involved (same altar, wall and framing):

| Photo | People | Combined score | Outcome |
|---|---|---|---|
| `IMG_20260821_104150724` | 2 (Subject_6, 15) | 0.905 | kept |
| `IMG_20260821_104202271` | 3 (Subject_6, 15, 16) | 0.855 | dropped |
| `IMG_20260821_104200988` | 3 (Subject_6, 15, 16) | 0.75 | dropped |

Log line: `diversifier dropped 2 pose-near-duplicate(s) from shortlist of 4`

## Why

`diversify_shortlist` in `agents/agent_director.py` compares photos only by
perceptual hash (pHash), not by who is in them. It keeps the best-scoring photo
and drops any later one within the threshold (`PHASH_DIVERSIFY_THRESHOLD = 16`,
`..._SCENE = 18` in `config.py`).

pHash distances: two-person vs `104202271` = 10, vs `104200988` = 12, and the two
three-person shots are 6 apart. All fall under the threshold, so the three count
as one photo and the two-person shot wins. The other two never reach Gemini.

## Not caused by face detection

Runs with the face index and with `--no-index` gave the same 4 picks and the same
18 subjects. Rerunning the Director with `--from-report` gave the same picks too.

## Proposed fix (not implemented)

Treat two photos as duplicates only if they are close in pHash **and** contain the
same set of people (`faces_present`). Expected result: keep the two-person shot and
`104202271`, drop `104200988`.

- Check the other places that use the same pHash threshold, such as `_dedup_selected_heroes`.
- A missed or extra background face would make two near-identical shots both survive.
- Lowering the thresholds to about 8 is a quicker option, but keeps more real duplicates.

Test without rerunning the VLM:

```
python main.py curate --from-report <output>/curation_report.json -o <new_output> --director-model gemini-3.5-flash-lite
```

## Related problems seen in the same runs

- **Ollama timeouts:** `qwen3-vl:4b` often exceeds `OLLAMA_TIMEOUT_SECONDS = 180`.
  A full run takes about 38 minutes.
- **Failed analysis scores zero:** `IMG_20260704_165724836` timed out and lost to
  the shot taken 3 seconds later. Failed photos should be flagged for review
  rather than ranked as bad.
