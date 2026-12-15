# Recommending an algorithm for a new instance

The **Recommendation** tab answers the question Instance Space Analysis is
for: *given a new instance, which algorithm should be used?*

## How it works

Choose what counts as good (near-best score, finished, or near-best and
fast; see [`footprints.md`](footprints.md)). For every algorithm InstanceLab
estimates the chance that it is good on the new instance:

- If the algorithm has at least three good and three not-good reference
  instances, the chance comes from the regularized logistic model of the
  Explanations tab, trained on the 13 standardized performance features.
- Otherwise there is nothing for a model to learn, and the chance is the
  algorithm's track record, `(good + 1) / (runs + 2)`.

The algorithm with the highest chance is recommended. The tab also lists the
three most similar reference instances and the algorithms that were good on
them, so the recommendation can be checked by eye, and places the instance on
the PILOT map.

If even the closest reference instance is farther away than any reference
instance is from its closest *other* road network, the instance is flagged as
unfamiliar and the recommendation as an extrapolation.

## Is it any good? Testing on unseen road networks

Every road network is held out in turn, with all its variants (real,
realistic, hardened, or a synthetic base and its hardened version). The
recommender is built from the remaining networks and chooses an algorithm for
each held-out instance. The *hit rate* is the share of instances where the
chosen algorithm was in fact good. It is compared with:

- **Always the best track record**: pick, without looking at the instance,
  the algorithm that was good most often on the other networks;
- **Random algorithm**: the expected hit rate of a random pick;
- **Best possible choice**: whether any algorithm was good on the instance.

On the class data (39 instances, 15 networks, near-best tolerance 1%):

| Good means | InstanceLab | Best track record | Random | Best possible |
|---|---:|---:|---:|---:|
| Near-best score | 0.90 (35/39) | 0.85 (33/39) | 0.38 | 1.00 |
| Near-best and fast | 0.87 (34/39) | 0.77 (30/39) | 0.26 | 1.00 |

Looking at the instance helps: the recommender chooses a good algorithm more
often than the best fixed rule, most clearly when speed counts. The
differences are two and four instances, so they show a direction, not a
precise effect size. For *finished* every strategy reaches 1.0, because some
algorithms always return a valid solution; that target does not separate
the strategies.

The tab also lets you pick any reference instance and see what the
recommender says when that instance's network is hidden, next to what
actually happened.

## Limits

- 39 instances from 15 networks are few; more instances, especially new
  road networks, would make both the models and the test stronger.
- The models are linear in the features. They cannot express "good only in
  a middle range" of a feature.
- The recommendation is only as good as the published runs. Runs that were
  never made count as unknown, not as failures.
