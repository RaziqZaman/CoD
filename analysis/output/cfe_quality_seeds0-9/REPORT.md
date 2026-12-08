# CFE quality analysis (generator suite)

Source: `evidence\replay\generator_suite`, `analysis\output\replay_seeds5-9\generator_suite` (training inputs) and `results\generator_suite`, `analysis\data\generator_suite_seeds5-9` (metrics).
CFEs analysed: 14976 rows across 240 generator x dataset x seed cells. Tables 1-3 use the CFEs of the `cod` arm.

Definitions:
- **flip rate**: share of CFEs whose teacher prediction equals the label used for training (the requested counterfactual class). 1 - flip rate = label-conflict rate.
- **p(label)**: teacher softmax probability (T=1) of the training label; 0.5 is the decision boundary.
- **near boundary**: 0.3 <= p(label) <= 0.7. **far past boundary**: p(label) > 0.9. **strong disagree**: p(label) < 0.1.
- **norm edit**: character Levenshtein distance between anchor and CFE divided by the longer length.
- **cod_minus_kd**: CoD accuracy minus KD accuracy on the same generator/dataset/seed (points).
- **collapse**: student macro-F1 < 0.4 (predicts essentially one class).

## 1. Per generator (all datasets)

| generator    |   n_cfe | flip_rate   |   mean_p_label | near_boundary_share   | far_past_boundary_share   | strong_disagree_share   |   median_norm_edit |   cod_minus_kd | cod_collapse_rate   |   n_runs |
|:-------------|--------:|:------------|---------------:|:----------------------|:--------------------------|:------------------------|-------------------:|---------------:|:--------------------|---------:|
| Qwen2.5-1.5B |     960 | 64%         |           0.63 | 4%                    | 58%                       | 30%                     |               0.62 |          -2.69 | 13%                 |       60 |
| SmolLM2-1.7B |     960 | 28%         |           0.29 | 4%                    | 23%                       | 64%                     |               0.42 |          -3.25 | 12%                 |       60 |
| Qwen2.5-3B   |     960 | 43%         |           0.44 | 5%                    | 36%                       | 48%                     |               0.41 |         -12.66 | 43%                 |       60 |
| Phi-3.5-mini |     912 | 85%         |           0.83 | 4%                    | 78%                       | 12%                     |               0.48 |           0.47 | 14%                 |       57 |

## 2. Per generator x dataset

| generator    | dataset      |   n_cfe | flip_rate   |   mean_p_label | near_boundary_share   | far_past_boundary_share   | strong_disagree_share   |   median_norm_edit |   cod_minus_kd | cod_collapse_rate   |   n_runs |
|:-------------|:-------------|--------:|:------------|---------------:|:----------------------|:--------------------------|:------------------------|-------------------:|---------------:|:--------------------|---------:|
| Qwen2.5-1.5B | amazon       |     160 | 79%         |           0.77 | 6%                    | 70%                       | 13%                     |               0.59 |           2.65 | 10%                 |       10 |
| Qwen2.5-1.5B | cola         |     160 | 41%         |           0.41 | 2%                    | 34%                       | 55%                     |               0.56 |          -2.47 | 0%                  |       10 |
| Qwen2.5-1.5B | imdb         |     160 | 64%         |           0.64 | 6%                    | 59%                       | 29%                     |               0.67 |          -0.59 | 0%                  |       10 |
| Qwen2.5-1.5B | sst2         |     160 | 81%         |           0.81 | 2%                    | 79%                       | 16%                     |               0.67 |          -4.22 | 30%                 |       10 |
| Qwen2.5-1.5B | yelp         |     160 | 70%         |           0.71 | 2%                    | 69%                       | 28%                     |               0.62 |         -11.84 | 20%                 |       10 |
| Qwen2.5-1.5B | sentiment140 |     160 | 46%         |           0.46 | 8%                    | 35%                       | 41%                     |               0.59 |           0.33 | 20%                 |       10 |
| SmolLM2-1.7B | amazon       |     160 | 39%         |           0.4  | 5%                    | 29%                       | 52%                     |               0.41 |          -1.77 | 20%                 |       10 |
| SmolLM2-1.7B | cola         |     160 | 33%         |           0.33 | 4%                    | 29%                       | 60%                     |               0.34 |          -1.62 | 0%                  |       10 |
| SmolLM2-1.7B | imdb         |     160 | 18%         |           0.21 | 3%                    | 15%                       | 77%                     |               0.45 |          -4.66 | 0%                  |       10 |
| SmolLM2-1.7B | sst2         |     160 | 32%         |           0.32 | 3%                    | 28%                       | 62%                     |               0.5  |          -4.86 | 10%                 |       10 |
| SmolLM2-1.7B | yelp         |     160 | 25%         |           0.25 | 2%                    | 23%                       | 72%                     |               0.53 |          -3.49 | 0%                  |       10 |
| SmolLM2-1.7B | sentiment140 |     160 | 22%         |           0.25 | 6%                    | 16%                       | 63%                     |               0.37 |          -3.06 | 40%                 |       10 |
| Qwen2.5-3B   | amazon       |     160 | 42%         |           0.44 | 9%                    | 34%                       | 43%                     |               0.41 |          -3.01 | 30%                 |       10 |
| Qwen2.5-3B   | cola         |     160 | 32%         |           0.34 | 4%                    | 28%                       | 56%                     |               0.37 |          -1.21 | 0%                  |       10 |
| Qwen2.5-3B   | imdb         |     160 | 44%         |           0.45 | 5%                    | 38%                       | 50%                     |               0.39 |         -22.56 | 50%                 |       10 |
| Qwen2.5-3B   | sst2         |     160 | 44%         |           0.46 | 2%                    | 41%                       | 48%                     |               0.47 |         -15.49 | 90%                 |       10 |
| Qwen2.5-3B   | yelp         |     160 | 46%         |           0.46 | 1%                    | 42%                       | 52%                     |               0.39 |         -29.46 | 50%                 |       10 |
| Qwen2.5-3B   | sentiment140 |     160 | 48%         |           0.47 | 8%                    | 35%                       | 41%                     |               0.42 |          -4.23 | 40%                 |       10 |
| Phi-3.5-mini | amazon       |     144 | 92%         |           0.89 | 5%                    | 85%                       | 2%                      |               0.47 |           5.21 | 11%                 |        9 |
| Phi-3.5-mini | cola         |     144 | 41%         |           0.41 | 8%                    | 33%                       | 52%                     |               0.39 |          -2.21 | 0%                  |        9 |
| Phi-3.5-mini | imdb         |     160 | 94%         |           0.92 | 2%                    | 91%                       | 3%                      |               0.49 |          -1.36 | 10%                 |       10 |
| Phi-3.5-mini | sst2         |     144 | 93%         |           0.92 | 3%                    | 88%                       | 4%                      |               0.51 |          -3.72 | 22%                 |        9 |
| Phi-3.5-mini | yelp         |     160 | 96%         |           0.96 | 0%                    | 95%                       | 4%                      |               0.49 |           1.68 | 0%                  |       10 |
| Phi-3.5-mini | sentiment140 |     160 | 89%         |           0.86 | 6%                    | 74%                       | 7%                      |               0.53 |           3.01 | 40%                 |       10 |

## 3. Where CoD CFEs sit relative to the teacher boundary (share of CFEs)

| generator    | <0.1 (teacher strongly disagrees)   | 0.1-0.3   | 0.3-0.5 (near boundary, not flipped)   | 0.5-0.7 (near boundary, flipped)   | 0.7-0.9   | >0.9 (far past boundary)   |
|:-------------|:------------------------------------|:----------|:---------------------------------------|:-----------------------------------|:----------|:---------------------------|
| Qwen2.5-1.5B | 30%                                 | 4%        | 2%                                     | 2%                                 | 4%        | 58%                        |
| SmolLM2-1.7B | 64%                                 | 5%        | 2%                                     | 2%                                 | 3%        | 23%                        |
| Qwen2.5-3B   | 48%                                 | 6%        | 3%                                     | 2%                                 | 5%        | 36%                        |
| Phi-3.5-mini | 12%                                 | 2%        | 2%                                     | 2%                                 | 4%        | 78%                        |

## 4. CoD - KD by label-conflict rate of the run (all generators, CoD runs)

| conflict_bin      |   n_runs |   mean_cod_minus_kd |   median_cod_minus_kd | collapse_rate   |
|:------------------|---------:|--------------------:|----------------------:|:----------------|
| 0-25% conflicting |       74 |               -1.56 |                  1.58 | 19%             |
| 25-50%            |       47 |               -7.53 |                 -4.82 | 28%             |
| 50-75%            |       94 |               -5.61 |                 -3.97 | 20%             |
| 75-100%           |       22 |               -4.19 |                 -4.57 | 14%             |

## 5. Run-level Spearman correlations with (arm accuracy - KD accuracy)

`within_dataset_*` removes dataset means first, so it is not driven by dataset differences.

| condition   | predictor              |   n_runs |   spearman_rho |   p_value |   within_dataset_rho |   within_dataset_p |
|:------------|:-----------------------|---------:|---------------:|----------:|---------------------:|-------------------:|
| cod         | conflict_rate          |      237 |         -0.212 |     0.001 |               -0.245 |              0     |
| cod         | mean_boundary_distance |      237 |         -0.084 |     0.196 |                0.046 |              0.483 |
| cod         | mean_norm_edit         |      237 |          0.181 |     0.005 |                0.232 |              0     |
| random_8    | conflict_rate          |      233 |         -0.257 |     0     |               -0.361 |              0     |
| random_8    | mean_boundary_distance |      233 |         -0.002 |     0.978 |                0.066 |              0.317 |
| random_8    | mean_norm_edit         |      233 |          0.143 |     0.029 |                0.238 |              0     |
| diverse_8   | conflict_rate          |      233 |         -0.125 |     0.056 |               -0.199 |              0.002 |
| diverse_8   | mean_boundary_distance |      233 |         -0.077 |     0.242 |                0.024 |              0.717 |
| diverse_8   | mean_norm_edit         |      233 |          0.083 |     0.204 |                0.181 |              0.006 |

## 6. Examples (CoD arm, short texts)

**Qwen2.5-1.5B | good: flipped, near boundary, small edit** (amazon, seed 0, label 1 -> 0, teacher p(label)=0.719, norm edit=0.3)

- anchor: I have read this book so many times...Its so good
- CFE: I have read this book too few times...its not that bad

**Qwen2.5-1.5B | good: flipped, near boundary, small edit** (amazon, seed 3, label 1 -> 0, teacher p(label)=0.894, norm edit=0.19)

- anchor: WHAT ELSE DO YA WANT ME TO SAY. ITS BEAUTIFUL, DAMMIT !!!!
- CFE: WHAT ELSE DO YA WANT ME TO SAY. IT'S BLOODY BAD, DAMMIT !!!

**Qwen2.5-1.5B | bad: not flipped, teacher confident in original class** (amazon, seed 0, label 0 -> 1, teacher p(label)=0.072, norm edit=0.56)

- anchor: This is a badly recorded and produced CD. You can do better.
- CFE: This CD has poor quality recording and production, but there are ways to improve.

**Qwen2.5-1.5B | bad: not flipped, teacher confident in original class** (amazon, seed 0, label 1 -> 0, teacher p(label)=0.021, norm edit=0.47)

- anchor: This novel is filled with intrigue, mystery and romance.
- CFE: This novel is laced with suspense, perplexity and affection.

**Qwen2.5-1.5B | bad: flipped but rewritten almost entirely** (amazon, seed 0, label 0 -> 1, teacher p(label)=0.886, norm edit=0.74)

- anchor: THE DOLL ROCKS!!!!!!!!!!!!!!P.S WHATS A TINKER TOY
- CFE: The doll rocks!!!!! P.S. What's a tinker toy?

**Qwen2.5-1.5B | bad: flipped but rewritten almost entirely** (amazon, seed 0, label 1 -> 0, teacher p(label)=0.933, norm edit=0.81)

- anchor: Bif rocks, and doesn't sound like No Doubt( who said that)
- CFE: It's difficult to determine if there is any musical value in these performances, given their unconventional choices and lack of adherence to established bands.

**SmolLM2-1.7B | good: flipped, near boundary, small edit** (amazon, seed 0, label 1 -> 0, teacher p(label)=0.883, norm edit=0.07)

- anchor: Its good I would recomend it to my friends
- CFE: Its bad I would recomend it to my friends

**SmolLM2-1.7B | good: flipped, near boundary, small edit** (amazon, seed 0, label 1 -> 0, teacher p(label)=0.888, norm edit=0.19)

- anchor: Your best bet is to go with the one disc special edition.
- CFE: Your best bet is to stay clear of the one disc special edition.

**SmolLM2-1.7B | bad: not flipped, teacher confident in original class** (amazon, seed 0, label 0 -> 1, teacher p(label)=0.068, norm edit=0.35)

- anchor: this is a very weird movie ! good luck finding the plot
- CFE: This movie is weird, and good luck finding the plot.

**SmolLM2-1.7B | bad: not flipped, teacher confident in original class** (amazon, seed 0, label 1 -> 0, teacher p(label)=0.035, norm edit=0.18)

- anchor: This novel is filled with intrigue, mystery and romance.
- CFE: This novel is filled with intrigue, mystery, and a terrible romance.

**SmolLM2-1.7B | bad: flipped but rewritten almost entirely** (amazon, seed 0, label 0 -> 1, teacher p(label)=0.83, norm edit=0.76)

- anchor: THE DOLL ROCKS!!!!!!!!!!!!!!P.S WHATS A TINKER TOY
- CFE: THE DOLL IS GRACIOUS!!!!!!!!!!P.S WHATS A GOOD TINKER TOY

This text has been revised to shift its class from negative to positive while keeping the original message intact.

**SmolLM2-1.7B | bad: flipped but rewritten almost entirely** (amazon, seed 0, label 0 -> 1, teacher p(label)=0.591, norm edit=0.81)

- anchor: Get a job and you "Actors" need to get a new job too.
- CFE: Rewrite the text to make it unambiguous and align with the positive sentiment classification. Ensure that the class change is reflected in the revised text while keeping the same wording.

**Qwen2.5-3B | good: flipped, near boundary, small edit** (amazon, seed 4, label 0 -> 1, teacher p(label)=0.862, norm edit=0.26)

- anchor: God save the Queen and Sharpe, the English Rambo
- CFE: God save the Queen and Sharpe, the British action hero

**Qwen2.5-3B | good: flipped, near boundary, small edit** (amazon, seed 5, label 0 -> 1, teacher p(label)=0.728, norm edit=0.3)

- anchor: Says enough...2 bad I had to give it at least one star
- CFE: Says enough...1 good It was worth at least one star

**Qwen2.5-3B | bad: not flipped, teacher confident in original class** (amazon, seed 0, label 0 -> 1, teacher p(label)=0.069, norm edit=0.27)

- anchor: this is a very weird movie ! good luck finding the plot
- CFE: this movie is very weird ! good luck missing the plot

**Qwen2.5-3B | bad: not flipped, teacher confident in original class** (amazon, seed 0, label 1 -> 0, teacher p(label)=0.037, norm edit=0.42)

- anchor: It is a fun movie that is worth watching again and again
- CFE: It's a fun movie, but I don't find myself wanting to watch it again and again.

**Qwen2.5-3B | bad: flipped but rewritten almost entirely** (amazon, seed 2, label 1 -> 0, teacher p(label)=0.852, norm edit=0.8)

- anchor: Very good product. The book is very readable.
- CFE: The book is unreadable. Very good product.

**Qwen2.5-3B | bad: flipped but rewritten almost entirely** (amazon, seed 3, label 1 -> 0, teacher p(label)=0.831, norm edit=0.72)

- anchor: Funny cool piece to have if you are a Simpsons fan.
- CFE: Not funny, not cool. If you're a Simpsons fan though, it's a funny cool piece to have.

**Phi-3.5-mini | good: flipped, near boundary, small edit** (amazon, seed 5, label 0 -> 1, teacher p(label)=0.648, norm edit=0.16)

- anchor: Despite the size of this book, no in-depth details are give
- CFE: Despite the size of this book, in-depth details are provided.

**Phi-3.5-mini | bad: not flipped, teacher confident in original class** (amazon, seed 2, label 0 -> 1, teacher p(label)=0.075, norm edit=0.45)

- anchor: First time I have ever actually thrown a video in the trash!
- CFE: First time I've ever actually discarded a video that no longer served its purpose!

**Phi-3.5-mini | bad: not flipped, teacher confident in original class** (amazon, seed 4, label 1 -> 0, teacher p(label)=0.024, norm edit=0.37)

- anchor: Thank you Professor Nasr, this book fills a scholarly gap.
- CFE: Thank you Professor Nasr, this book complicates my understanding.

**Phi-3.5-mini | bad: flipped but rewritten almost entirely** (amazon, seed 0, label 0 -> 1, teacher p(label)=0.964, norm edit=0.74)

- anchor: THE DOLL ROCKS!!!!!!!!!!!!!!P.S WHATS A TINKER TOY
- CFE: THE DOLL SHINES GLEAMING! P.S. A cherished Tinker Toy delight!

**Phi-3.5-mini | bad: flipped but rewritten almost entirely** (amazon, seed 1, label 0 -> 1, teacher p(label)=0.98, norm edit=0.75)

- anchor: boo... disappointing. Excepted Gladys, got nothing close.
- CFE: Delighted, Gladys, found more than expected.
