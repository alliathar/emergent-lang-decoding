# Reimplementing Lazaridou et al. 2018: findings

We reimplement [Emergence of Linguistic Communication from Referential Games with Symbolic and
Pixel Input](Papers/1804.03984v1.pdf) (Lazaridou, Hermann, Tuyls & Clark, ICLR 2018) from scratch
in PyTorch. The authors released neither code nor data. The only public code is
[NickLeoMartin/emergent_comm_rl](https://github.com/NickLeoMartin/emergent_comm_rl), an unofficial,
unfinished reimplementation of the symbolic study, which is where our VisA files come from.
Commands are in [README.md](README.md); Level 1 (our 2D shapes warm-up) is in [FINDINGS.md](FINDINGS.md).

All numbers are from a laptop CPU. "Train" is greedy accuracy on the training concepts, as in the
paper's Table 1.

## Study 1: symbolic input (VisA)

### Results: maximum message length 2, 5 and 10 (3 seeds each)

Our setup is `configs/visa_ours.yaml`: the paper's game, agents and 0/1-reward REINFORCE, with
Adam (lr 1e-3) and a running-mean baseline, 50k steps. Per-run numbers are in
`results/summaries/visa_ours.csv`. Mean ± std over seeds 0, 1, 2; paper values from its Tables 1 and 2.

| | Length 2: ours | Paper | Length 5: ours | Paper | Length 10: ours | Paper |
|---|---|---|---|---|---|---|
| Train accuracy (chance 0.20) | 0.66 ± 0.25 | 0.92 | 0.60 ± 0.35 | 0.98 | 0.63 ± 0.14 | 0.99 |
| Test (unseen concepts) | 0.62 ± 0.18 | 0.74 | 0.55 ± 0.31 | 0.77 | 0.59 ± 0.11 | 0.82 |
| Unigram chimeras | 0.41 ± 0.06 | 0.39 | 0.38 ± 0.16 | 0.41 | 0.42 ± 0.06 | 0.47 |
| Uniform chimeras | 0.28 ± 0.08 | 0.31 | 0.30 ± 0.10 | 0.32 | 0.30 ± 0.03 | 0.43 |
| Lexicon size (train) | 10 ± 5 | 31 | 22 ± 26 | 293 | 27 ± 7 | 355 |
| Topsim (train) | 0.33 ± 0.03 | 0.13 | 0.16 ± 0.14 | 0.16 | 0.27 ± 0.11 | 0.26 |
| Novel messages, test / unigram / uniform (%) | 1 / 5 / 7 | 1 / 5 / 3 | 0 / 5 / 1 | 70 / 88 / 87 | 9 / 17 / 14 | 98 / 99 / 100 |
| Runs that learned (train > 0.5) | 2 / 3 | – | 2 / 3 | – | 2 / 3 | – |
| Mean message length (train) | 1.96 | – | 4.37 | – | 7.01 | – |

Per seed (train / test / unigram / uniform accuracy, lexicon size):

| Length | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 2 | 0.80 / 0.73 / 0.43 / 0.37, 14 | 0.81 / 0.73 / 0.46 / 0.26, 12 | **0.37** / 0.41 / 0.35 / 0.20, 4 |
| 5 | 0.83 / 0.77 / 0.52 / 0.34, 51 | 0.76 / 0.69 / 0.42 / 0.38, 12 | **0.20** / 0.20 / 0.20 / 0.20, 3 |
| 10 | 0.78 / 0.70 / 0.47 / 0.34, 30 | **0.50** / 0.48 / 0.35 / 0.27, 19 | 0.61 / 0.60 / 0.43 / 0.28, 32 |

The random-message ablation stays at chance (0.19–0.21 on test) in every run that learned, so the
listener really uses the message. Every topsim is significant (permutation test, p = 0.001)
except the failed length-5 run (p = 0.42).

### What we reproduce

- **Communication on unseen objects, and how it degrades.** Runs that learned reach 0.69–0.77 on
  unseen test concepts against the paper's 0.74–0.82, and our chimera accuracies are within a few
  points of the paper's at every length. The ordering is the same: test > unigram chimeras >
  uniform chimeras, so generalisation falls as novel objects become less like the training data.
- **Structure.** Topsim is positive and significant, as in the paper, and of a similar size
  (0.16–0.33 against 0.13–0.26).
- **Longer messages give larger lexicons** (10 → 22 → 27 messages) and, at length 10, some novel
  messages for unseen objects (9–17%), the paper's "productivity". The paper's trends point the
  same way; ours are much weaker (next section).

### What we do not reproduce, and why

1. **Lower training accuracy (0.60–0.66 against 0.92–0.99).** Two causes we can show:
   - *Unstable runs.* One run in three got stuck at every length (0.37, chance, 0.50), which pulls
     the mean down. Runs that learned reach 0.76–0.83. The paper reports one number per setting
     and does not say how many runs failed, so we cannot tell whether theirs were more stable or
     only the successes were reported.
   - *Much less training.* We trained 50k steps; the paper's Figure 2 runs to ~1.6M. The weaker
     length-10 runs only started learning after 25k–30k steps and had little time left. We could
     not afford the paper's budget on a CPU (about 7 hours per run), and the paper's own settings
     do not learn at all within ours (above). Whether more steps would close the gap is untested.
2. **Far smaller lexicons (10–27 against 31–355) and few novel messages.** Our speakers settle on
   a few ambiguous messages: in runs that learned, 8–32 training concepts share each message,
   against the paper's ~11 at length 2 and ~1 at lengths 5 and 10. The paper itself links ambiguity to lower accuracy (31 messages, 92% at length
   2), so this probably explains much of point 1: with fewer messages, more targets share a message
   with a distractor. The paper says the number of messages rises with length and training as
   agents escape this "partial pooling" optimum; with 50k steps ours mostly did not escape.
3. **Higher topsim than the paper at length 2 (0.33 against 0.13).** With fewer, coarser messages
   that track broad categories, similar concepts share messages more often, which raises topsim.
   This matches what we saw in Level 1 (FINDINGS.md §1): read topsim together with lexicon size.
4. **Differences we introduced, which could shift the numbers by a few points:** our VisA
   filtering (487 concepts, 626 attributes, against 463 and 573), the optimizer, learning rate and
   baseline (needed to learn at all in our budget), and how chimeras pick their number of
   attributes (unspecified in the paper).

Not done: the paper's context-dependent distractors from MSCOCO co-occurrence statistics (its
Section 3.2 and Figure 2).

### What we built, and how it differs from the paper

| | Paper | Ours |
|---|---|---|
| Data | VisA, 463 concepts, 573 attributes, ~11 per concept | VisA, **487** concepts, **626** attributes, 13.1 per concept (see below) |
| Split | 363 train / 100 test | 387 train / 100 test |
| Game | K = 5, alphabet 100, max length 2 / 5 / 10, stop symbol | same |
| Agents | sigmoid MLP encoder, single-layer LSTMs, size 50, dot-product pointing | same |
| Learning | REINFORCE on a 0/1 reward for both agents, entropy 0.01 (speaker) / 0.001 (listener), batch 32 | same |
| Optimizer | RMSprop, lr 1e-4, no baseline mentioned | **Adam, lr 1e-3, running-mean baseline** |
| Training length | up to ~1.6M steps (Figure 2) | **50k steps** |
| Topsim | −Spearman(Levenshtein, cosine similarity), permutation test | same (Spearman with cosine *distance*, which is the same number) |
| Chimeras | "property-based" (unigram) and uniform sampling | the number of attributes per chimera is drawn from the training concepts (the paper does not say) |

**VisA filtering.** The paper keeps 463 of 500 concepts and 573 of 636 attributes after removing
homonyms, but does not say exactly how. Our copy of VisA has 510 concepts and 683 attributes. We
drop every concept with a "(sense)" suffix such as `bat_(animal)` and any bare concept sharing its
base name (23 concepts), and drop attributes the annotators tagged `<no_evidence/>`. That gives 487
concepts and 626 attributes, the closest we got to the paper's numbers. Five pairs of training
concepts have identical attribute vectors, so they are never distractors for each other.

### Why we changed the optimizer: the paper's settings do not learn in our budget

Pilot runs, message length 2, one seed (`results/visa_pilot/`):

| Setting | Steps | Train acc (chance 0.20) | Speaker entropy at the end |
|---|---|---|---|
| **Paper exact:** RMSprop 1e-4, no baseline | 100k | 0.21 | 4.60 (= ln 100: uniformly random) |
| RMSprop 1e-4 + baseline | 100k | 0.21 | 4.59 |
| RMSprop 1e-3 + baseline | 50k | 0.18 greedy (0.38 sampled, still rising) | 3.36 |
| **Adam 1e-3 + baseline** | 30k | 0.60 | 2.39 |

With the paper's settings both agents stay at chance for 100k steps, with the speaker still choosing
symbols uniformly at random. This matches the long flat start in the paper's Figure 2 (accuracy
stays at 0.2 for roughly the first 200k–800k steps, out of ~1.6M). At about 15 ms per step on our
CPU, 1.6M steps is about 7 hours per run, or about 60 hours for the 9-run sweep. A GPU would not
help: the model is tiny and the time is per-step Python overhead, not arithmetic. We therefore kept
everything else from the paper and changed only the optimizer and learning rate, plus a baseline.
`configs/paper_visa.yaml` keeps the exact settings.

### Baseline vs plain REINFORCE vs Gumbel (Extension 1, first look)

Same agents, Adam 1e-3, length 2, 30k steps, fixed-length messages, one seed:

| Learning | Train | Test | Unigram chimeras | Uniform chimeras | Lexicon (train) |
|---|---|---|---|---|---|
| Plain REINFORCE (no baseline) | 0.41 | 0.38 | 0.33 | 0.25 | 6 |
| REINFORCE + baseline | 0.60 | 0.60 | 0.35 | 0.31 | 7 |
| Gumbel-softmax | 0.83 | 0.68 | 0.31 | 0.24 | 23 |

Plain REINFORCE stalled after 5k steps; the baseline (lower-variance gradient) let learning
continue; Gumbel, which gives the speaker an exact gradient through the message, learned fastest
and used the most messages. One seed only.

### A hypothesis we ruled out: an overconfident listener

In the pilots the listener's cross-entropy kept rising while its accuracy stayed flat, so it was
becoming confidently wrong. We tested whether a larger listener entropy bonus would keep it exploring
(stop symbol on, Adam 1e-3 + baseline, length 2, 30k steps, one seed):

| Listener entropy bonus | Train | Test | Lexicon |
|---|---|---|---|
| 0.001 (paper) | 0.78 | 0.68 | 11 |
| 0.01 | 0.76 | 0.70 | 11 |
| 0.1 | 0.21 (nothing learned) | 0.20 | 4 |

A larger bonus does not help, and a much larger one prevents learning. We keep the paper's value.
These runs also scored higher than the earlier 0.60 run although the speaker never used the stop
symbol at length 2, which points to large seed-to-seed variation; the 3-seed sweep above measures it.

### The only public reimplementation

[NickLeoMartin/emergent_comm_rl](https://github.com/NickLeoMartin/emergent_comm_rl) (Keras, archived
2020) cannot serve as a reference to check our results against. It covers Study 1 only and never
finished it: messages are a single symbol, the listener scores candidates with a softmax over
concatenated inputs rather than the paper's dot product, it trains with batch size 1, and the only
results it reports are at chance after 100 updates. It also has bugs that would affect any numbers:
the target is never placed in the last of the 5 slots, its topographic similarity pairs messages
with the wrong vectors (it removes list items while iterating) and has the wrong sign, and its XML
reader drops every attribute after a `<no_evidence/>` tag. Our sanity checks are therefore our own
baselines: chance, the random- and fixed-message ablations, and the no-communication listener.

## Study 2: pixel input (rendered 3D scenes)

### The data

The paper's MuJoCo scenes were not released, so we render our own to its description
([data/scenes.py](data/scenes.py)): one object per 124×124 image, 8 colours × 5 shapes, 100 scenes
per combination with a random floor colour, location and rotation (4000 scenes), split 75/25.
Games A–D follow Table 3: A has 19 distractors; B, C and D have 1; C and D show the listener the
target from a "different viewpoint", which we implement as the same scene with the object moved;
D keeps 5 of the 8 colours so that colours and shapes are balanced. Not specified by the paper,
and chosen by us: floor colours, camera, lighting, object sizes, placement area, which 5 colours
game D keeps, and which 2500 scenes game C uses.

**Distractors are drawn uniformly, so they can share the target's colour and shape.** The paper
implies this: its Table 5 gives 98.8% for a listener that knows colour and shape in the
1-distractor games, exactly what you get when 1 distractor in 40 has the target's colour and shape
and the listener then guesses (1 − 1/40 × 1/2 = 0.9875).

### Pilot findings (game B, one seed)

**The paper's batch normalisation is necessary.** With our small Level 1 CNN (no batch norm), both
agents' CNNs collapsed: every unit of the last conv layer output zero for every image (dead ReLUs),
so the listener gave both candidates the same score and the loss sat at exactly ln 2 for 10k steps,
even with Gumbel. The scenes are mostly floor and the object is small, so at the start the CNN's
features barely differ between images (spread 0.002), and training drove them to zero. The paper's
8-layer CNN, with batch norm after every layer, does not collapse.

**REINFORCE did not learn on pixels; Gumbel did.** Game B, 124×124, the paper's CNN, 15k steps:

| Learning | Val accuracy (chance 0.50) | Listener loss | Speaker entropy |
|---|---|---|---|
| Gumbel | **0.83** (rising) | 0.26 | 1.06 |
| REINFORCE (paper's 0/1 reward, + baseline, Adam 1e-3) | 0.47 | exploded to ~600 | 4.47 (≈ uniform) |
| + gradient clipping (norm 1) | 0.48 | exploded to ~1600 | 4.53 |
| + sigmoid on the CNN output (bounded scores) | 0.49 | 0.7 (bounded) | 4.48 |
| Listener trained by cross-entropy, speaker by REINFORCE | 0.52 | 0.693 (tied scores) | 4.60 |

A fifth pilot (REINFORCE with listener entropy bonus 0.01) ran in the same Kaggle session, but its
output was lost before we could read it, so we do not report it.

The exploding listener scores were a symptom, not the cause: bounding them (sigmoid) did not help.
The underlying problem is a deadlock. The speaker starts by sending random symbols (entropy ≈ ln 100);
the listener cannot learn to use random messages, so it learns to ignore them (most clearly in the
last row, where it settles on tied scores); and then the speaker's reward does not depend on what it
says, so REINFORCE gets no signal. Gumbel escapes because the listener's gradient reaches the speaker
directly through the message. In Study 1 REINFORCE did escape, probably because VisA vectors need no
visual learning: here both agents must learn to see from scratch with one bit of feedback per game.

We therefore run the Table 3 sweep with Gumbel and the paper's CNN, agents and games
(`configs/scenes_gumbel.yaml`), and one REINFORCE run 10× longer (150k steps) as evidence.

<!-- STUDY 2 RESULTS -->
