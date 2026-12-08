# Evaluating Counterfactual Quality in Few-Shot Counterfactual Distillation
 
Raziq Zaman, Yuyang Wang, Jonathan Rueffer. Extends Hamman et al., *Few-Shot Knowledge Distillation of LLMs With Counterfactual Explanations* (NeurIPS 2025).
 
## 1. Introduction
 
Knowledge distillation (KD) trains a small student model to imitate a large teacher model. However, this process often requires a lot of training data. To address this issue, the authors of *Few-Shot Knowledge Distillation of LLMs With Counterfactual Explanations* (NeurIPS 2025) present a novel strategy: counterfactual-explanation-infused distillation (CoD).
The main premise of CoD is to spend half of the few-shot budget of *k* examples on *counterfactual explanations* (CFEs). A CFE is a minimal edit of a real example that flips the teacher's prediction ("I loved the movie" (positive) → "I hated the movie" (negative)).
In theory, each example-CFE pair straddles the teacher's decision boundary, so with just a few pairs, the student should be able to map that boundary efficiently.
The paper's CoD evaluation uses GPT-4o to write the CFEs, and the authors find that CoD beats KD by an average of +7.2 points at k = 8, +4.7 at k = 32, and 0 at k = 512. These tests were run across six binary text-classification datasets with two model families: DeBERTa-v3 and Qwen2.5.

**Our research questions:**
- **RQ1 (generator):** Does CoD still beat KD when the CFEs come from free, open-source, instruction-tuned models instead of GPT-4o?
- **RQ2 (validity):** Do generated CFEs actually flip the teacher's prediction? Do they lie close to its decision boundary?
- **RQ3 (diversity):** Can several CFEs per real example, each changing it in a *different* direction, improve accuracy, even when individual CFEs don't flip the teacher or aren't near the boundary?
 
## 2. Methodology
 
**General setup** ([`diverse_cod/`](diverse_cod/)):
- **Models:** frozen DeBERTa-v3-base teachers and a DeBERTa-v3-small student.
- **Budget:** k = 32 training examples.
- **Training:** loss = cross-entropy + 20·T²·KL(teacher‖student), with T = 2; 10 epochs.
- **Evaluation:** accuracy of the final checkpoint.
- **Datasets:** Amazon, CoLA, IMDb, SST-2, Yelp, Sentiment140, filtered to short texts.
- **Comparisons:** every comparison is paired by seed. Arms that can't be built are recorded as infeasible.
 
**RQ1: replacing GPT-4o. with four open generators** We use Phi-3.5-mini, Qwen2.5-1.5B, Qwen2.5-3B, and SmolLM2-1.7B, on 6 datasets × 10 seeds, with four arms:
- **KD:** 32 real examples.
- **CoD:** 16 real examples + 1 CFE each.
- **random_8:** 8 real examples + 3 CFEs each, picked at random.
- **diverse_8:** 8 real examples + 3 CFEs each, picked to spread out their directions in teacher representation space.
 
In this experiment, every CFE is trained with the opposite label of its original, even when the teacher's label does not agree. ([analysis](analysis/README.md)).
 
**RQ2: measuring validity of generated CFEs.** For every CFE we record:
- **Flip:** whether the frozen teacher agrees the CFE belongs to the target class.
- **Distance to the boundary:** the teacher's logit margin *d*, where 0 is the boundary and |d| < 1 means teacher probability 0.27–0.73.
 
We then correlate these with each run's CoD − KD gap ([`cfe_quality.py`](analysis/cfe_quality.py), [`cfe_margin.py`](analysis/cfe_margin.py)).
 
**RQ3: diversifying CFEs.** We diversify CFEs in two ways, with both using Phi-3.5 to generate the counterfactuals, 5 datasets (CoLA excluded), and 30 seeds.
- **Prompting:** we either resample the paper's prompt 16 times, or rotate through **eight editing strategies** (lexical, entity, composition, syntax, context, domain phrase, implication, minimal phrase).
- **Selection:** from each pool, an optimizer picks exactly 3 CFEs per original. It either maximizes the minimum angle between their directions (diversity) or minimizes the teacher margin (boundary), optionally keeping only teacher-flipped CFEs (+ flip).
- **Control:** the orginal paper's CoD method (with Phi-3.5 instead of GPT-4o), which uses 16 original examples and 16 corresponding greedy CFE from the paper's prompt.
 
On one Yelp example, the 16 rewrites from the paper's prompt changed the sentence in nearly the same direction (mean pairwise angle 2.6°), while the custom prompt's rewrites varied more (14.2°). ([figures](results/phi10_no_cola_20261204/analysis/)).
 
## 3. Results
 
**RQ1: With open generators, CoD does not beat KD.** Mean accuracy (%) over 6 datasets and 10 seeds; in brackets, the paired difference to KD with a 95% bootstrap CI ([table](analysis/output/condition_table_10seeds.csv)):
 
| Generator | KD | CoD | random_8 | diverse_8 |
|---|---:|---:|---:|---:|
| Phi-3.5-mini | 73.2 | 73.3 (+0.4 [−2.2, 3.1]) | 74.9 (+1.6) | 70.9 (−2.5) |
| Qwen2.5-1.5B | 73.2 | 70.6 (−2.7 [−5.9, 0.4]) | 67.5 (−5.8) | 68.6 (−4.7) |
| Qwen2.5-3B | 73.2 | 60.6 (−12.7 [−15.9, −9.4]) | 56.6 (−16.6) | 59.9 (−13.4) |
| SmolLM2-1.7B | 73.2 | 70.0 (−3.2 [−5.3, −1.3]) | 63.8 (−9.4) | 67.2 (−6.1) |
 
The paper reports +4.7 at this budget of *k* = 32. In our runs, CoD at best ties KD. Of the 24 generator × dataset cells, only one is clearly above KD (Phi on Amazon) and five are clearly below.
 
**RQ2: Many CFEs don't flip the teacher, and almost none sit near the boundary.**
- **Flip rates:** the teacher agrees a CFE is flipped for only **85%** (Phi), **64%** (Qwen-1.5B), **43%** (Qwen-3B), and **28%** (SmolLM) of CFEs. The rest are trained on labels the teacher disagrees with.
- **Flips track the loss to KD:** runs with more conflicting CFEs lose more to KD (Spearman −0.21 across runs; −0.24 after removing dataset means). However, the relationship is noisy: Phi, at 85%, still only ties KD.
- **Boundary distance:** only **about 5%** of CFEs (4.6–6.0% by generator) have |d| < 1, compared with **3%** of real sentences. The median |d| is 4.4–4.5 for CFEs versus 4.8 for real sentences. In other words, CFEs are about as far from the boundary as ordinary data.
- **Proximity doesn't predict accuracy gains:** how close a run's CFEs are to the boundary doesn't predict its CoD − KD gap (within-cell Spearman 0.02; [margin data](analysis/output/cfe_margin_seeds0-9/)).
- **Where CFEs land:** generators differ mostly in which side their CFEs land on. Phi generates CFEs deep into the target class, whereas SmolLM leaves most of them deep in the original class.
 
**RQ3: Diversity helps only in one specific configuration.**
- **Early screens were negative:**
  - On SST-2, diverse selection was worse than random by −2.75 points [−5.13, −0.38].
  - On Emotion, a +10.5-point screen became −14.2 on fresh seeds ([report](diverse_cod/BOUNDARY_STUDY_RESULTS.md)).
- **In the generator suite, diverse_8 − random_8 depended on the generator:** +3.4 (SmolLM) and +3.3 (Qwen-3B), whose CIs exclude 0; +1.1 (Qwen-1.5B), whose CI crosses 0; and −4.1 (Phi).
  - This follows how much the generator's rewrites differ: randomly selected Phi CFEs differ in direction by a mean of 24°, compared with 43–62° for the other generators.
  - diverse_8 stays below KD and CoD for every generator.
  - Diverse selection also picks more unflipped CFEs than random selection (for example, a 21% vs. 31% flipped share with SmolLM).
 
**The configuration that worked.** In the Phi-3.5 30-seed suite, the strategy prompt, plus a teacher flip required, plus diversity selection, using only 8 real examples, worked well. Mean accuracy (%):
 
| Method | Amazon | IMDb | SST-2 | Yelp | Sent140 |
|---|---:|---:|---:|---:|---:|
| KD (32 real) | 69.4 | 85.4 | 65.7 | 85.4 | 56.7 |
| Paper CoD (16 + 16) | 66.0 | 78.4 | 61.3 | 87.4 | 54.0 |
| Boundary · custom + flip (8 + 24) | 70.5 | 85.4 | 62.8 | 83.6 | 61.7 |
| **Diversity · custom + flip (8 + 24)** | **70.9** | **86.8** | **67.9** | 86.8 | **63.7** |
 
Paired differences of that configuration, in points, with unadjusted 95% t-intervals; **bold** marks intervals that exclude 0 ([data](results/phi30_no_cola_20261207/analysis/run_metrics.csv)):
 
| vs. | Amazon | IMDb | SST-2 | Yelp | Sent140 |
|---|---|---|---|---|---|
| KD | +1.6 [−3.6, 6.7] | +1.4 [−0.1, 2.9] | +1.9 [−2.7, 6.4] | +1.4 [−1.9, 4.7] | **+7.1 [1.9, 12.3]** |
| Paper CoD | +5.0 [−0.0, 10.0] | **+8.8 [3.7, 13.8]** | **+7.9 [1.8, 13.9]** | −0.5 [−2.5, 1.5] | **+9.4 [3.7, 15.1]** |
| Boundary + flip | +0.4 [−2.1, 3.0] | +1.4 [−0.7, 3.5] | **+5.1 [1.6, 8.6]** | +3.2 [−0.2, 6.6] | +2.0 [−1.0, 4.9] |
 
## 4. Conclusion
 
- **RQ1:** CoD's advantage does not transfer from GPT-4o to the small open generators we tested. At best it ties KD, and at worst it loses by about 13 points. The generator changes both how large the effect is and which way it goes.
- **RQ2:** The paper's mechanism assumes CFEs that flip the teacher and sit near its boundary. However, our tested open generators often produced neither.
  - Wrong labels seem to be part of the problem. When we re-trained with only teacher-flipped Phi CFEs (5 seeds), CoD rose to **+7.6 points over KD** [4.1, 11.2] ([flip-only data](analysis/output/flip_only_seeds5-9/)).
  - Boundary proximity, which was important in the original paper's mechanism, did not explain which runs did well.
- **RQ3:** Directional diversity is not a dependable substitute for real labels.
  - It helps only when the generator's rewrites actually differ.
  - With flipped Phi CFEs from the default generator, 16 originals × 1 CFE beat 8 × 3 by about 5 points.
  - With a strategy prompt, flips, and diversity selection, 8 originals matched or exceeded 32-example KD on average on all five datasets, and clearly beat the paper-style control on 3 of 5. Nevertheless, this is a conditional and exploratory result to be confirmed with a pre-registered protocol.
 
## 5. Limitations
 
- **Requiring flips made many runs infeasible:**
  - Paper CoD + flip could be trained in only 11 of 150 conditions.
  - The flip-only reruns were feasible in 22 of 27 Phi runs; CoLA was never feasible.
  - The other generators had too few flipped CFEs for a flip-only rerun.
- **Missing runs can favor easier cases.** Paired intervals cover only seeds where both arms ran (395 of 1,650 Phi-suite conditions were infeasible).
- **These are exploratory statistics.** We compared many configurations without correcting for multiple tests. The 30-seed suite reuses seeds 0–9, so it isn't an independent confirmation. Our best configuration beats KD with a CI excluding 0 only on Sentiment140.
- **Not a replication of the paper.** Our setup differs in six ways: open-source generators instead of GPT-4o; sampling at temperature 0.9 instead of a single query at temperature 0; only k = 32; 10 epochs with final-checkpoint evaluation (the paper reports the best of 100 epochs); locally trained teachers; and datasets filtered to short texts.
- **Seeds 5–9 of the generator suite used retrained teachers** for five of six datasets. Their accuracy differs from the original teachers by 0–2 points.
- **Teacher flips and angles are proxies.** A flip doesn't prove a CFE is semantically valid, and angular spread doesn't prove boundary coverage.
 
## Reproduce
 
```bash
git clone --branch diverse-cod --single-branch https://github.com/RaziqZaman/CoD.git && cd CoD
bash scripts/setup_diverse_cod.sh --analysis          # CPU analysis environment
python analysis/condition_table.py                     # RQ1 table
python analysis/cfe_quality.py ...; python analysis/cfe_margin.py   # RQ2 (full commands: analysis/README.md)
```
 
The RQ3 paired table is recomputed from [`results/phi30_no_cola_20261207/analysis/run_metrics.csv`](results/phi30_no_cola_20261207/analysis/run_metrics.csv). Training configs are in [`diverse_cod/config/`](diverse_cod/config/) and runners in [`scripts/`](scripts/). Earlier studies and audits are in [`HANDOFF.md`](HANDOFF.md), [`reports/`](reports/), and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).
 
