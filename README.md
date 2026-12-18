# ComputationalPathAtlas

**Status: written by Claude (Opus 5.5) and tested only on a random tiny model (plumbing, and the page renders). It
has not run on Qwen yet. There are no results here yet.**

```
python3.13 -m pip install -r requirements.txt
python3.13 atlas.py
```

One command, Qwen3-1.7B (the pinned checkpoint the other repos use), float32 on a 12 GB card. It writes
`runs/<time>/atlas.json` and **`atlas.html`**: one self-contained page, so open it in a browser. Set
`HF_HOME=D:\hf_cache` first if C: is small.

## What it is

A map of a frozen Qwen's 28 blocks, built for operations rather than concepts. It records where an operation can be
done, whether it can be carried to another block, where a finished result can become input again, and whether trouble
can be seen one step ahead. It is the navigation layer for ThoughtMachine.

The operations are seven made-up words, each taught in context with five examples:

| cue | operation |
| --- | --- |
| zorp | opposite |
| blick | capital |
| vurn | female |
| vlorb | past |
| plim | young |
| drask | kind |
| plunk | next in a sequence |

An operation's effect at block l is the "journey" Δ_l(x): the state after the five examples minus the state of the
bare frame, at the answer position. All scores are on held-out word families or held-out sequences, checked against
meaning.

## The four maps

**1. Geography.** At every block from 4 to 26, something is added to the bare frame's state:

* **mean**: one fixed vector per operation
* **learned**: a low-rank map from the state
* **oracle**: the word's own Δ

Each operation's block is chosen on validation families. The page also shows the geometry of Δ: how well different
words' changes agree, how large Δ is relative to the state, and how fast its direction turns from block to block. The
ProceduralAImemory run showed that capital works at blocks 17–19 and dies at 20 while the oracle stays near 1.00, and
that past starts at 18. This map shows all seven operations at every block.

**2. Transport.** A linear map from block s to block m is fitted on ordinary text: the model's own continuations,
generated with a repetition penalty because the greedy ones looped. The best block's mean operation is carried through
the map and added at block m. It is compared with block m's own mean, with the same vector not carried, and with the
oracle.

* If capital is carried past block 20, the operation still exists there, in other coordinates.
* If not, something ended at 20: the rule can no longer run, and only the answer can be written.

**3. Re-entry.** next is applied k = 1..6 times, and each step's result goes to the next step's slot as one of:

| mode | what the next slot gets |
| --- | --- |
| text | the top token as a word |
| snap | the top token's own slot state at block 8 (ProceduralAImemory's oracle register, the one that worked) |
| soft 4, soft 16 | a probability mix of the top-k tokens' slot states |
| soft emb 1, soft emb 8 | the same mix of input embeddings, written at the embedding layer |
| ridge | ProceduralAImemory's learned register, which collapsed at step 2 |

Every mode gets the same tasks and the same examples. For each mode, the run also counts how often a step just
**repeats the previous answer**. That tests the explanation for the collapse: the ridge register carries "what to
say", not "what it is". The same modes run the four compositions with varying answers.

**4. Difficulty.** Do signals at step s predict whether step s+1 will be right? The signals are confidence (p1),
the margin to the second token, entropy, and drift of the late state between steps. Each gets an AUC, so the page
shows whether anything adds to plain confidence. That is the signal a controller needs to decide when to fall back to
inner speech.

## How to read it

* **Transport:** carried ≈ native means the operation is the same one in moving coordinates. Carried ≈ raw ≈ 0 past a
  block means the operation ends there.
* **Re-entry:** snap ≈ text means canonicalising onto real words, without decoding, is enough. If soft k beats snap,
  keeping some ambiguity helps. If soft emb beats slot writes, re-entering from the bottom is better than from block 8.
* **ridge repeats high at step 2:** the collapse is explained.
* **Difficulty:** margin, entropy or drift well above p1 means there is something to monitor besides confidence.

## Files

* `atlas.py`: the four maps
* `page.py`: atlas.json → atlas.html (`python page.py runs/<time>/atlas.json` to redraw)
* `lm.py`, `data.py`, `data/words.json`: shared with ProceduralAImemory

Options: `--ops opposite,capital,next`, `--modes "text,snap,soft 4,ridge"`, `--reach 4` (blocks to transport to),
`--kmax 6`, `--per-k 6`, `--tiny`.

MIT licence. Qwen3 is Apache 2.0.
