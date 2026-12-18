# ComputationalPathAtlas

```
python3.13 -m pip install -r requirements.txt
python3.13 atlas.py          about 12 minutes on an RTX 3060; open runs/<time>/atlas.html
```

## First run (Dec 18 2026, `runs/20261218-095333`, 12.3 min): what it showed

**1. Operations live in a window, blocks 17–19.** Mean / learned / oracle hit on held-out families:

| op | 16 | 17 | 18 | 19 | 20 | 21 | 23 | 26 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| capital | .69/.54/.65 | .96/.96/.96 | 1/1/1 | 1/1/1 | **.12/.08/1** | 0/0/1 | 0/0/1 | .35/.23/1 |
| opposite | .59/.65/.47 | .82/.88/.76 | .88/.88/.94 | .76/.82/.94 | .76/.71/.88 | .71/.71/.88 | 0/0/.88 | 0/0/.88 |
| kind | .40/.27/.87 | .87/.87/.80 | 1/1/.87 | **.13/.20/.53** | 0/0/.53 | 0/0/.53 | 0/0/.60 | 0/0/.47 |
| young | .36/.27/.36 | .82/.73/.64 | .64/.73/.64 | .45/.55/.55 | **.09/0/.82** | .09/0/.82 | 0/0/.73 | 0/0/.73 |
| past | 0/0/0 | .04/.04/.12 | **.96/1/.96** | .88/.85/.85 | .92/.92/.85 | .88/.81/.85 | .54/.54/.77 | .92/.88/.77 |
| next | .03/.03/.03 | .13/.08/.10 | .15/.18/.18 | .21/.15/**.69** | .13/0/.69 | .03/0/.72 | 0/0/.69 | .03/.03/.72 |

Nothing works before block 15. A reusable operation (mean, learned) exists from about 17 and stops at 19–20 for
capital, kind and young, while the oracle (that word's own answer) can still be written at every later block. This
is the same boundary as the J-space → motor turn found in the J-space work and the arithmetic answer transplant (donor
answer wins from block 20). Past tense starts later (18) and lasts longer. next has no reusable operation at any block
(mean ≤ 0.21), but its oracle works from 19 on held-out letters, planets and notes.

**2. Transport across the boundary works for some operations, not all.** Source = the best block. Native / carried /
raw / oracle:

* **past, 18 → 21:** native .88, carried **.88**, raw **0**, oracle .85. Its coordinates move, and a map fitted on
  ordinary text follows them.
* **capital, 17 → 20:** native .12, carried **.58**, raw .12, oracle 1. Carried beats the block's own mean. At
  17 → 21: carried .15.
* **kind, 19 → 21:** native 0, carried .33.
* **opposite, 17 → 20:** native .76, carried .35. Here transport is worse than the block's own mean.

So block 20 is not one wall. For some operations the rule survives in moved coordinates. For others it ends.

**3. Handing a result on.** next, right at step 1..6, with the same tasks and examples for every mode:

| | fit sequences | held-out sequences |
| --- | --- | --- |
| text | .91 .81 .71 .65 .60 .50 | .58 .43 .35 .25 .16 .22 |
| **snap** (top word's slot state) | .91 .85 .76 .71 .64 **.64** | .58 .43 .33 .23 .19 .17 |
| **soft 4** | .91 .83 .68 .61 .62 .55 | .58 .47 .41 .30 .27 **.28** |
| soft emb 1 | identical to text (it is the same forward pass: a check) | |
| ridge | .91 .02 0 0 0 0 | .58 .03 0 0 0 0 |

Snap is best on the familiar sequences, and soft 4 is best on the held-out ones and on opposite twice (.82 against
text .72). Text is best on young of female and past of opposite (.70 / .85). With about 20 tasks per step, gaps under
about .10 are within noise.

**My explanation for ridge was wrong.** It repeats the previous answer only 0.05–0.22 of the time. It lands off the
word manifold and the next step produces something unrelated (Gemini's reading).

**4. Seeing failure coming.** AUC for "the next step will be right":

| | p1 (confidence) | margin | entropy |
| --- | --- | --- | --- |
| text | .73 | .74 | .73 |
| snap | .73 | .73 | .72 |
| soft 4 | .79 | .79 | .78 |

On held-out sequences confidence scores .62–.72. Margin and entropy add nothing over plain confidence. Drift scored
.36–.48 (the scale is inverted, so more drift goes with failure), a weak signal of its own. That first run had three
scoring flaws ChatGPT found: tied scores, steps past a task's end, and entropy over only the top 16 tokens. They are
fixed now and change only this table.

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
