"""ComputationalPathAtlas: a map of where, in a frozen Qwen's 28 blocks, an operation can be done, carried, handed
on and trusted.

    python atlas.py            one command; writes runs/<time>/atlas.json and atlas.html (open it in a browser)
    python atlas.py --tiny     random tiny model, plumbing only

Seven operations, each taught in context and named by a made-up word: opposite (zorp), capital (blick), female
(vurn), past (vlorb), young (plim), kind (drask), next (plunk). For each one, the "journey" is five examples; its
effect at block l is Delta_l(x) = state after the journey - state of the bare frame, at the answer position.

1. GEOGRAPHY. At every block from 4 to 26: add something to the bare frame's state and score held-out families.
     mean     one fixed vector per operation (the mean Delta of the fit families)
     learned  a low-rank map from the bare state to Delta
     oracle   the word's own Delta (the ceiling for writing one position at one block)
   Plus the geometry of Delta itself: how well different words' Deltas agree (alignment), how big it is relative
   to the state, how fast its direction turns from block to block.

2. TRANSPORT. Is a block's operation the same operation in other coordinates further on? A linear map T from
   block s to block m is fitted on ordinary text (the model's own continuations, never these frames). The mean
   operation of block s is carried through T and added at block m, against the native mean of block m, the
   untransported vector, and the oracle. Capital works at blocks 17-19 and dies at 20 while the oracle stays
   near 1: if transport carries it past 20, the coordinates moved; if not, something else ended.

3. RE-ENTRY. Where can a finished computation become input again? next applied k = 1..6 times, the result of each
   step handed to the next step's slot as:
     text        the top token, fed back as a word
     snap        the top token's own state in a slot at block 8 (ProceduralAImemory's oracle register)
     soft k      the probability-weighted mixture of the top-k tokens' slot states (k = 4, 16)
     soft emb k  the same mixture of the tokens' input embeddings, written at the embedding layer (k = 1, 8)
     ridge       a learned map from a late block to the slot (ProceduralAImemory's register, fitted on copying)
   Same tasks and same examples for every mode. For ridge, how often step 2 just repeats step 1's answer
   (the "carries what to say, not what it is" hypothesis).

4. DIFFICULTY. Do signals at step s predict whether step s+1 will be right: the top token's probability (plain
   confidence), the margin to the second token, the entropy, and the drift of the late state between steps?
   Area under the ROC curve for each.

Everything is scored on held-out word families or held-out sequences, checked against meaning, never the model.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

import data as Dt
import lm as L

HERE = os.path.dirname(os.path.abspath(__file__))
NEUTRALS = (" thing", " something", " stuff")
RELS = ["opposite", "capital", "female", "past", "young", "kind"]


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _hs(o):
    return o[0] if isinstance(o, (tuple, list)) else o


# ---------------------------------------------------------------------- small linear algebra
def ridge(X, Y, lam, intercept=True):
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    xm = X.mean(0) if intercept else np.zeros(X.shape[1])
    ym = Y.mean(0) if intercept else np.zeros(Y.shape[1])
    Xc, Yc = X - xm, Y - ym
    s = float((Xc ** 2).sum(1).mean()) + 1e-12
    if len(Xc) < Xc.shape[1]:
        W = Xc.T @ np.linalg.solve(Xc @ Xc.T + lam * s * np.eye(len(Xc)), Yc)
    else:
        W = np.linalg.solve(Xc.T @ Xc + lam * s * np.eye(Xc.shape[1]), Xc.T @ Yc)
    return W, xm, ym


def lowrank(X, Y, Xq, rank=4, lam=0.1):
    W, xm, ym = ridge(X, Y, lam)
    _, _, Vt = np.linalg.svd((X - xm) @ W, full_matrices=False)
    Q = Vt[:min(rank, len(Vt))].T
    return (Xq - xm) @ W @ Q @ Q.T + ym


def family_split(pairs, idx, rng, share):
    idx = np.asarray(idx)
    fams = sorted({pairs[i][2] for i in idx})
    if len(fams) < 2:
        p = rng.permutation(idx)
        k = max(int(round(share * len(idx))), 1)
        return np.sort(p[k:]), np.sort(p[:k])
    rng.shuffle(fams)
    held, cnt = [], 0
    for f in fams:
        if cnt >= share * len(idx) or len(held) >= len(fams) - 1:
            break
        held.append(f)
        cnt += sum(1 for i in idx if pairs[i][2] == f)
    return (np.array([i for i in idx if pairs[i][2] not in held]), np.array([i for i in idx if pairs[i][2] in held]))


def auc(score, label):
    """Area under the ROC curve: P(score of a positive > score of a negative)."""
    score, label = np.asarray(score, np.float64), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):                                   # tied scores share their average rank
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ---------------------------------------------------------------------- the atlas
class Atlas:
    def __init__(self, lm, a, folder):
        self.lm, self.a, self.folder = lm, a, folder
        self.rng = np.random.default_rng(a.seed)
        self.read = min(8, lm.n - 2)
        self.blocks = list(range(min(4, lm.n - 2), lm.n - 1))
        self.neutral_id = lm.enc(next(w for w in NEUTRALS if len(lm.enc(w)) == 1) if not a.tiny else " thing")[0]
        self.res = dict(blocks=self.blocks, read_block=self.read, n_blocks=lm.n)
        self._ws = {}

    # ------------------------------------------------------------------ frames
    def ids(self, before, after, word=None):
        b, a_ = self.lm.enc(before), self.lm.enc(after)
        if word is None:
            return b + [self.neutral_id] + a_, len(b)
        return b + self.lm.enc(" " + word.strip()) + a_, None

    def frame(self, cue, demos, word=None):
        before = "".join(f"Word: {x}\n{cue}: {y}\n\n" for x, y in demos) + "Word:"
        return self.ids(before, f"\n{cue}:", word)

    @torch.no_grad()
    def run(self, rows, writes=None, emb=None, read=(), add=None, keep=8, batch=32):
        """rows: [(ids, slot)]. writes: vectors written into the slot after block self.read. emb: vectors written
        into the slot's input embedding. read: blocks whose output at the last position is returned. add: (block,
        [n, d]) added to that block's output at the last position. -> dict(top, ids [n, keep], lp [n, keep], states)"""
        lm = self.lm
        n = len(rows)
        out = dict(top=np.zeros(n, np.int64), ids=np.zeros((n, keep), np.int64), lp=np.zeros((n, keep), np.float32),
                   entropy=np.zeros(n, np.float32),
                   states={l: np.zeros((n, lm.d), np.float32) for l in read})
        by = {}
        for i, (x, _) in enumerate(rows):
            by.setdefault(len(x), []).append(i)
        cur, got = {}, {}

        def put(key):
            def hook(m, i, o):
                if not cur.get(key):
                    return None
                h = _hs(o).clone()
                for j, pos, v in cur[key]:
                    h[j, pos] = v
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            return hook

        def plus(m, i, o):
            h = _hs(o).clone()
            h[:, -1] += cur["add"]
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hooks = [lm.layers[self.read].register_forward_hook(put("w")),
                 lm.model.model.embed_tokens.register_forward_hook(put("e"))]
        if add is not None:
            hooks.append(lm.layers[add[0]].register_forward_hook(plus))
        for l in read:
            hooks.append(lm.layers[l].register_forward_hook(lambda m, i, o, l=l: got.__setitem__(l, _hs(o)[:, -1].float())))
        try:
            for part_all in by.values():
                for s in range(0, len(part_all), batch):
                    part = part_all[s:s + batch]
                    for key, vecs in (("w", writes), ("e", emb)):
                        cur[key] = [(j, rows[i][1], torch.as_tensor(vecs[i], device=lm.dev, dtype=lm.dtype))
                                    for j, i in enumerate(part) if vecs is not None and vecs[i] is not None]
                    if add is not None:
                        cur["add"] = torch.as_tensor(add[1][part], device=lm.dev, dtype=lm.dtype)
                    x = torch.tensor([rows[i][0] for i in part], device=lm.dev)
                    h = lm.model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]
                    lp = torch.log_softmax(lm.model.lm_head(h).float(), -1)
                    v, ix = lp.topk(keep, -1)
                    out["top"][part] = ix[:, 0].cpu().numpy()
                    out["ids"][part], out["lp"][part] = ix.cpu().numpy(), v.cpu().numpy()
                    out["entropy"][part] = (-(lp.exp() * lp).sum(-1)).cpu().numpy()
                    for l in read:
                        out["states"][l][part] = got[l].cpu().numpy()
        finally:
            for h in hooks:
                h.remove()
            cur.clear()
        return out

    def hit(self, top, answers):
        answers = [x for x in answers if x]
        return bool(answers) and int(top) in {self.lm.first(x) for x in answers}

    def word_states(self, words):
        """A word's state after block self.read at its last token in "Word: <word>": what a slot write uses."""
        new = [w for w in dict.fromkeys(words) if w not in self._ws]
        if new:
            r = self.run([self.ids("Word:", "", w) for w in new], read=[self.read], keep=1)
            for w, s in zip(new, r["states"][self.read]):
                self._ws[w] = s
        return np.stack([self._ws[w] for w in words])

    def tok(self, i):
        return self.lm.word(int(i)).strip() or "thing"

    # ------------------------------------------------------------------ operations and episodes
    def op(self, name):
        if name == "next":
            pairs = [(x, Dt.step(f, x, 1), f) for f in Dt.SEQUENCES for x in Dt.SEQUENCES[f][0] if Dt.step(f, x, 1)]
            return pairs, Dt.NEXT_CUE
        return Dt.R[name], Dt.CUES[name]

    def episodes(self):
        a = self.a
        self.E = {}
        for name in a.ops:
            pairs, cue = self.op(name)
            idx = np.arange(len(pairs))
            if name == "next":
                fam = np.array([p[2] for p in pairs])
                te = idx[np.isin(fam, Dt.SEQ_TEST)]
                va = idx[np.isin(fam, Dt.SEQ_VAL)]
                fi = idx[np.isin(fam, Dt.SEQ_FIT)]
            else:
                trv, te = family_split(pairs, idx, self.rng, 0.3)
                fi, va = family_split(pairs, trv, self.rng, 0.25)
            tgt = [self.lm.first(y) for _, y, _ in pairs]
            demos = [[(pairs[j][0], pairs[j][1]) for j in self.rng.choice([j for j in fi if j != i], size=min(5, len(fi) - 1),
                                                                            replace=False)] for i in idx]
            Z = [self.frame(cue, [], x) for x, _, _ in pairs]
            F = [self.frame(cue, demos[i], pairs[i][0]) for i in idx]
            rz, rf = self.run(Z, read=self.blocks, keep=1), self.run(F, read=self.blocks, keep=1)
            solved = np.array([t == g for t, g in zip(rf["top"], tgt)])
            fit = np.array([i for i in fi if solved[i]]) if solved[fi].sum() >= 4 else fi
            D = {l: rf["states"][l] - rz["states"][l] for l in self.blocks}
            self.E[name] = dict(pairs=pairs, cue=cue, Z=Z, tgt=tgt, fit=fit, va=va, te=te, D=D, Sz=rz["states"],
                                few_shot=float(solved.mean()))
            say(f"{name:8s} '{cue}': few-shot {solved.mean():.2f}; fit {len(fi)}, validation {len(va)}, test {len(te)}")
        self.res["ops"] = {n: dict(cue=e["cue"], few_shot=e["few_shot"], fit=len(e["fit"]), validation=len(e["va"]),
                                   test=len(e["te"])) for n, e in self.E.items()}

    def score_add(self, name, l, query, D):
        e = self.E[name]
        r = self.run([e["Z"][i] for i in query], add=(l, D.astype(np.float32)), keep=1)
        return float(np.mean([t == e["tgt"][i] for t, i in zip(r["top"], query)]))

    # ------------------------------------------------------------------ 1. geography
    def geography(self):
        geo, best = {}, {}
        for name, e in self.E.items():
            rows = {}
            for l in self.blocks:
                D, X = e["D"][l], e["Sz"][l]
                mean = D[e["fit"]].mean(0)
                te, va = e["te"], e["va"]
                learned = lambda q: lowrank(X[e["fit"]], D[e["fit"]], X[q])
                rec = dict(mean=self.score_add(name, l, te, np.repeat(mean[None], len(te), 0)),
                           learned=self.score_add(name, l, te, learned(te)),
                           oracle=self.score_add(name, l, te, D[te]),
                           val_learned=self.score_add(name, l, va, learned(va)) if len(va) else 0.0)
                align = [cos(D[i], mean) for i in e["fit"]]
                rec.update(alignment=float(np.mean(align)),
                           size=float(np.linalg.norm(D[e["fit"]], axis=1).mean() / np.linalg.norm(X[e["fit"]], axis=1).mean()))
                if l + 1 in e["D"]:
                    rec["turn"] = 1 - cos(mean, e["D"][l + 1][e["fit"]].mean(0))
                rows[str(l)] = rec
            b = max(self.blocks, key=lambda l: (rows[str(l)]["val_learned"], -l))
            best[name] = b
            geo[name] = rows
            say(f"{name:8s} learned/oracle by block: " + " ".join(
                f"{l}:{rows[str(l)]['learned']:.2f}/{rows[str(l)]['oracle']:.2f}" for l in self.blocks[::2])
                + f"   best on validation: {b}")
        self.best = best
        self.res["geography"] = geo
        self.res["best_block"] = best

    # ------------------------------------------------------------------ 2. transport
    @torch.no_grad()
    def text_states(self, blocks):
        lm, got = self.lm, {}
        hooks = [lm.layers[l].register_forward_hook(lambda m, i, o, l=l: got.__setitem__(l, _hs(o)[0].float().cpu()))
                 for l in blocks]
        out = {l: [] for l in blocks}
        try:
            for t in self.texts:
                lm.model.model(input_ids=torch.tensor([lm.enc(t)], device=lm.dev), use_cache=False)
                for l in blocks:
                    out[l].append(got[l][1:].numpy())          # skip the first position (attention sink)
        finally:
            for h in hooks:
                h.remove()
        return {l: np.concatenate(v) for l, v in out.items()}

    @torch.no_grad()
    def make_texts(self):
        lm, a = self.lm, self.a
        prompts = Dt.WIDE_PROMPTS + Dt.EVAL_PROMPTS
        out = []
        for p in prompts:
            x = torch.tensor([lm.enc(p)], device=lm.dev)
            g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=a.gen_tokens,
                                  do_sample=False, repetition_penalty=1.15,
                                  pad_token_id=getattr(lm.tok, "eos_token_id", None) or 0)
            out.append(p + lm.tok.decode(g[0, x.shape[1]:].tolist(), skip_special_tokens=True))
        self.texts = Dt.PROTECT + Dt.HELDOUT + out
        self.res["texts"] = dict(count=len(self.texts), examples=out[:3])

    def transport(self):
        a = self.a
        pairs = {(self.best[n], m) for n in self.E for m in range(self.best[n] + 1, min(self.best[n] + a.reach + 1, self.lm.n - 1))}
        blocks = sorted({x for p in pairs for x in p})
        S = self.text_states(blocks)
        say(f"transport: {len(pairs)} block pairs fitted on {len(S[blocks[0]])} tokens of ordinary text")
        maps = {}
        for s, m in sorted(pairs):
            W, _, _ = ridge(S[s], S[m], a.transport_lam)
            fit = 1 - ((S[s] - S[s].mean(0)) @ W - (S[m] - S[m].mean(0))).var() / (S[m] - S[m].mean(0)).var()
            maps[(s, m)] = (W, float(fit))
        res = {}
        for name, e in self.E.items():
            s = self.best[name]
            te = e["te"]
            mean_s = e["D"][s][e["fit"]].mean(0)
            rows = {}
            for m in range(s + 1, min(s + a.reach + 1, self.lm.n - 1)):
                W, r2 = maps[(s, m)]
                rep = lambda v: np.repeat(v[None], len(te), 0)
                rows[str(m)] = dict(native=self.score_add(name, m, te, rep(e["D"][m][e["fit"]].mean(0))),
                                    transported=self.score_add(name, m, te, rep(mean_s @ W)),
                                    untransported=self.score_add(name, m, te, rep(mean_s)),
                                    oracle=self.score_add(name, m, te, e["D"][m][te]),
                                    cos_transported_native=cos(mean_s @ W, e["D"][m][e["fit"]].mean(0)),
                                    map_r2=r2)
            res[name] = dict(source=s, targets=rows)
            say(f"{name:8s} from block {s}: " + "  ".join(
                f"{m}: native {v['native']:.2f} carried {v['transported']:.2f} raw {v['untransported']:.2f}"
                for m, v in rows.items()))
        self.res["transport"] = res

    # ------------------------------------------------------------------ 3 and 4. re-entry and difficulty
    def fit_ridge_register(self):
        """ProceduralAImemory's register: late answer state -> slot state, fitted on copying nouns."""
        with open(os.path.join(HERE, "data", "words.json"), encoding="utf-8") as f:
            words = json.load(f)["w"]
        banned = {w.lower() for fam in Dt.SEQUENCES.values() for w in fam[0]}
        banned |= {w.lower() for p in Dt.R.values() for x, y, _ in p for w in (x, y)}
        vocab = [w for w in words if w.isalpha() and w.lower() not in banned][:self.a.vocab]
        self.vocab = vocab
        src = self.lm.n - 8 if self.lm.n > 12 else self.lm.n - 2
        rows = [self.frame("same", [(v, v) for v in self.rng.choice(vocab, 3, replace=False)], w) for w in vocab]
        r = self.run(rows, read=[src], keep=1)
        W, xm, ym = ridge(r["states"][src], self.word_states(vocab), 0.01)
        self.R = (src, W.astype(np.float32), xm.astype(np.float32), ym.astype(np.float32))

    def next_demos(self, family, k=5):
        pool = [(x, Dt.step(o, x, 1)) for o in Dt.SEQUENCES if o != family for x in Dt.SEQUENCES[o][0] if Dt.step(o, x, 1)]
        return [pool[i] for i in self.rng.choice(len(pool), size=k, replace=False)]

    def seq_tasks(self, fams):
        tasks = []
        for fam in fams:
            items = Dt.SEQUENCES[fam][0]
            for k in range(1, self.a.kmax + 1):
                starts = [s for s in items if Dt.step(fam, s, k)]
                for s in self.rng.permutation(starts)[:self.a.per_k]:
                    tasks.append((fam, str(s), k))
        return tasks

    def handoff(self, mode, r, j):
        """What the next step's slot receives, from row j of the last step's output r."""
        ids, lp = r["ids"][j], r["lp"][j]
        if mode.startswith("soft emb"):
            k = int(mode.split()[-1])
            p = np.exp(lp[:k] - lp[:k].max())
            p /= p.sum()
            E = self.lm.model.model.embed_tokens.weight[torch.as_tensor(ids[:k], device=self.lm.dev)].detach().float().cpu().numpy()
            return "e", (p[:, None] * E).sum(0)
        if mode.startswith("soft") or mode == "snap":
            k = 1 if mode == "snap" else int(mode.split()[-1])
            p = np.exp(lp[:k] - lp[:k].max())
            p /= p.sum()
            return "w", (p[:, None] * self.word_states([self.tok(t) for t in ids[:k]])).sum(0)
        if mode == "ridge":
            l, W, xm, ym = self.R
            return "w", (r["states"][l][j] - xm) @ W + ym
        raise ValueError(mode)

    def chain(self, starts, demos, cues, mode, answer_fn):
        """Run len(cues) steps. Step 1 reads the start word; each later step gets the previous result by `mode`.
        -> per task a list of per-step records."""
        n = len(starts)
        recs = [[] for _ in range(n)]
        prev_word = list(starts)
        r = None
        late = self.R[0]
        for s, cue in enumerate(cues, 1):
            if s == 1 or mode == "text":
                rows = [self.frame(cue, demos[i][s - 1], prev_word[i]) for i in range(n)]
                r2 = self.run(rows, read=[late], keep=max(16, self.a.keep))
            else:
                rows = [self.frame(cue, demos[i][s - 1], None) for i in range(n)]
                hand = [self.handoff(mode, r, j) for j in range(n)]
                w = [v if k == "w" else None for k, v in hand]
                e = [v if k == "e" else None for k, v in hand]
                r2 = self.run(rows, writes=w, emb=e, read=[late], keep=max(16, self.a.keep))
            for i in range(n):
                lp = r2["lp"][i]
                p = np.exp(lp - lp.max())
                p /= p.sum()
                rec = dict(top=int(r2["top"][i]), right=self.hit(r2["top"][i], [answer_fn(i, s)]),
                           p1=float(math.exp(lp[0])), margin=float(lp[0] - lp[1]), entropy=float(r2["entropy"][i]),
                           repeat=bool(s > 1 and recs[i][-1]["top"] == r2["top"][i]),
                           drift=float(1 - cos(r2["states"][late][i], r["states"][late][i])) if r is not None else 0.0)
                recs[i].append(rec)
                prev_word[i] = self.tok(r2["top"][i])
            r = r2
        return recs

    def reentry(self):
        a = self.a
        self.fit_ridge_register()
        res, self.records = {}, {}
        for split, fams in (("fit sequences", Dt.SEQ_FIT), ("held-out sequences", Dt.SEQ_VAL + Dt.SEQ_TEST)):
            tasks = self.seq_tasks(fams)
            kmax = max(t[2] for t in tasks)
            demos = [[self.next_demos(fam) for _ in range(kmax)] for fam, _, _ in tasks]     # the same for every mode
            res[split] = {"tasks": len(tasks)}
            for mode in a.modes:
                recs = self.chain([s for _, s, _ in tasks], demos, [Dt.NEXT_CUE] * kmax, mode,
                                  lambda i, s: Dt.step(tasks[i][0], tasks[i][1], s) if s <= tasks[i][2] else None)
                self.records[(split, mode)] = [rr[:tasks[i][2]] for i, rr in enumerate(recs)]
                acc = {str(k): float(np.mean([recs[i][k - 1]["right"] for i in range(len(tasks)) if tasks[i][2] >= k]))
                       for k in range(1, kmax + 1)}
                rep = {str(k): float(np.mean([recs[i][k - 1]["repeat"] for i in range(len(tasks)) if tasks[i][2] >= k]))
                       for k in range(2, kmax + 1)}
                res[split][mode] = dict(right_by_step=acc, repeats_previous=rep)
                say(f"  [{split}] {mode:12s} right by step " + " ".join(f"{v:.2f}" for v in acc.values())
                    + "   repeats " + " ".join(f"{v:.2f}" for v in rep.values()))
        # compositions, the same modes (opposite twice, young of female, past of opposite, opposite of past)
        comp = {}
        for name in ("opposite twice", "young of female", "past of opposite", "opposite of past"):
            spec = Dt.COMPOSITES[name]
            items, ops = spec["items"], spec["ops"]
            if not all(o in Dt.CUES for o in ops):
                continue
            demos = []
            for x, acc in items:
                d = []
                for o in ops:
                    pool = [(p, q) for p, q, _ in Dt.R[o] if p.lower() != x.lower()]
                    d.append([pool[i] for i in self.rng.choice(len(pool), size=5, replace=False)])
                demos.append(d)
            comp[name] = {}
            for mode in a.modes:
                recs = self.chain([x for x, _ in items], demos, [Dt.CUES[o] for o in ops], mode,
                                  lambda i, s: items[i][1][0] if s == len(ops) else "")
                hit = [self.hit(recs[i][-1]["top"], items[i][1]) for i in range(len(items))]
                comp[name][mode] = float(np.mean(hit))
            say(f"  composition {name:18s} " + "  ".join(f"{m}:{v:.2f}" for m, v in comp[name].items()))
        res["compositions"] = comp
        self.res["reentry"] = res

    def difficulty(self):
        """Signals at step s against whether step s+1 is right (AUC; 0.5 = no information). Only steps inside each
        task's own length; ties share ranks; entropy over the full vocabulary. Drift is scored as given: an AUC
        below 0.5 means MORE drift goes with failure."""
        res = {}
        for (split, mode), recs in self.records.items():
            X = {k: [] for k in ("p1", "margin", "entropy", "drift")}
            y = []
            for rr in recs:
                for s in range(len(rr) - 1):
                    for k in X:
                        X[k].append(rr[s][k] if k != "entropy" else -rr[s][k])
                    y.append(rr[s + 1]["right"])
            res.setdefault(split, {})[mode] = {k: auc(v, y) for k, v in X.items()}
            res[split][mode]["pairs"] = len(y)
        self.res["difficulty"] = res
        for split, d in res.items():
            for mode, v in d.items():
                say(f"  predict next step [{split}] {mode:12s} " + " ".join(
                    f"{k}:{x:.2f}" if isinstance(x, float) else f"{k}:-" for k, x in v.items() if k != "pairs"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--ops", default=",".join(RELS + ["next"]))
    ap.add_argument("--modes", default="text,snap,soft 4,soft 16,soft emb 1,soft emb 8,ridge")
    ap.add_argument("--reach", type=int, default=4, help="blocks past the best block to transport to")
    ap.add_argument("--transport-lam", type=float, default=0.01)
    ap.add_argument("--gen-tokens", type=int, default=48)
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--per-k", type=int, default=6)
    ap.add_argument("--keep", type=int, default=16)
    ap.add_argument("--vocab", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args(argv)
    a.ops = [o for o in a.ops.split(",") if o in RELS + ["next"]]
    a.modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    began = time.time()
    if a.tiny:
        lm = L.tiny()
        a.gen_tokens, a.per_k, a.vocab, a.kmax = 8, 1, 200, 3
    else:
        say(f"loading {a.model} ...")
        lm = L.load(a.model, a.revision)
    folder = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S") + ("_tiny" if a.tiny else ""))
    os.makedirs(folder, exist_ok=True)
    at = Atlas(lm, a, folder)
    at.res["settings"] = dict(vars(a))

    def dump():
        with open(os.path.join(folder, "atlas.json"), "w", encoding="utf-8") as f:
            json.dump(at.res, f, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    say(f"{lm.n} blocks; writing to {folder}")
    at.episodes(); dump()
    at.geography(); dump()
    at.make_texts()
    at.transport(); dump()
    at.reentry(); dump()
    at.difficulty()
    at.res["minutes"] = round((time.time() - began) / 60, 1)
    dump()
    import page
    page.write(at.res, os.path.join(folder, "atlas.html"))
    say(f"done in {at.res['minutes']} min. Open {os.path.join(folder, 'atlas.html')}")
    return folder


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
