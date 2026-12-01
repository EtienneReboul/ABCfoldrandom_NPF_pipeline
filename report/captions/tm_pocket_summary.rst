The pocket-first calls of all 53 NPFs. Every fitted model of every protein is labelled from its own pocket (pyKVFinder: which side of the TM mid-plane the substrate-site cavity opens to), independently of the TM-helix Ca PCA and of the GMM of step 4.

**Composition** (top): the fraction of a protein's models in each bin. The three grey bins are not states: *no pocket* (the CDD site is fragmented into cavities none of which reaches ``tm_pockets.min_cdd_frac`` coverage -- excluded, not forced into a state, so a protein with many of them has its Occ count as a lower bound), *other* (open on both sides at once or leaking into the lipid: a bad model), *occluded-large* (sealed but not compacted).

**Sampled** (second): a filled square means the state has at least ``tm_pocket_states.min_models`` models from at least ``min_seeds`` distinct (backend, seed) runs; an open square means it does not, and that protein supports no claim about that state. A white cross marks a sampled state whose models are ``backend_dominance`` or more from one backend: real, but one backend's opinion rather than a consensus.

**Median pocket volume** (third), log scale. The expected ordering is IF > OF > Occ, and it holds for every protein: the pocket call reproduces it without ever being given a volume. A black ring would mark a protein whose Occ models are not the tightest.

**Agreement with step 5** (bottom): the fraction of models given the same label by the PCA-extremity rule. Low is not in itself a failure -- the pocket-first branch exists because the PCA/GMM labelling was unreliable -- but a protein below 0.5 is one where the two methods genuinely disagree and the conclusion rests on the pocket alone. A red bar marks ``geom_agrees = False``: the OF and IF models are not geometrically distinguishable (their Ca bundle opening differs by less than ``min_geom_gap``), so the call cannot be cross-checked against the geometry at all.

``trustworthy`` in the table means all three states sampled and both consistency checks passed. It is a statement about sampling and internal consistency, not about the biology. Table: ``reports/tm_pocket_states/summary.csv``.
