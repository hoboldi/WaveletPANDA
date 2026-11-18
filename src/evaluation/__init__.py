"""Quantitative evaluation of explanations, after Nauta et al. (2023), "From anecdotal evidence
to quantitative evaluation methods: a systematic review on evaluating explainable AI",
ACM Comput Surv 55(13s):1-42, doi:10.1145/3583558 (Table 3, §6).

Each metric takes a common.Batch (the tiles of one explanations_<label>.pt with the model)
plus keyword arguments, and returns a dict of per-tile tensors [B] (2-D tensors are curves,
with their x values under "curve_x"). scripts/evaluate.py runs them and writes the results.

Implemented, by Co-12 property (Nauta's method names):

| Property | Method | Metric |
|---|---|---|
| Correctness | Single Deletion | single_deletion |
| Correctness, Output-completeness, Compactness | Incremental Deletion (MoRF, LeRF, random; ROAD fill) | incremental_deletion |
| Correctness | Model Parameter Randomization Check (cascading, grouped stages) | parameter_randomization |
| Output-completeness | Preservation Check, Deletion Check | preservation_deletion |
| Output-completeness | Fidelity (LIME/SHAP surrogate, RDE) | fidelity |
| Consistency | determinism (§6.3, "in practice") | determinism |
| Consistency | Implementation Invariance (another seed) | implementation_invariance |
| Continuity | Stability for Slight Variations | stability |
| Contrastivity | Target Sensitivity | target_sensitivity |
| Contrastivity | Data Randomization Check | data_randomization |
| Covariate complexity | Covariate Regularity | covariate_regularity |
| Compactness | Size | size |
| Coherence | Alignment with Domain Knowledge (Gleason masks) | localisation |
| Coherence | XAI Methods Agreement | coherence.methods_agreement (scripts/evaluate.py, several files) |

Not implemented, and why:
- Explanation Randomization Check: needs an explanation built into the model (none yet).
- Controlled Synthetic Data Check: needs a synthetic data set (left out).
- Predictive Performance: for transparent models (f = e) only; the models' accuracy is in
  experiments/<run>/test.yaml.
- Fidelity for Slight Variations, Connectedness, Counterfactual Compactness, Pragmatism,
  Redundancy: for surrogate rules or counterfactual explanations.
- Target Discriminativeness: a heatmap says where, not which class; the class is in the tissue.
- Covariate Homogeneity: needs concepts or prototypes.
- Perceptual Realism, Confidence Accuracy, Simulated User Study, Human Feedback Impact:
  need generated images, uncertainty estimates or users.
Composition, Confidence, Context and Controllability are therefore not measured.

To add a metric: write fn(batch, **kwargs) -> dict in the file of its property and add it here.
"""
from .coherence import localisation
from .common import Batch
from .completeness import fidelity, preservation_deletion
from .complexity import covariate_regularity, size
from .consistency import determinism, implementation_invariance
from .continuity import stability
from .contrastivity import data_randomization, target_sensitivity
from .correctness import incremental_deletion, parameter_randomization, single_deletion

METRICS = {
    # Correctness
    "single_deletion": single_deletion,
    "incremental_deletion": incremental_deletion,          # also Output-completeness, Compactness
    "parameter_randomization": parameter_randomization,    # re-explains 4-6 times
    # Output-completeness
    "preservation_deletion": preservation_deletion,
    "fidelity": fidelity,                                  # LIME, SHAP, RDE
    # Consistency
    "determinism": determinism,                            # re-explains once
    "implementation_invariance": implementation_invariance,  # needs against=<run with another seed>
    # Continuity
    "stability": stability,                                # re-explains n_samples + 1 times
    # Contrastivity
    "target_sensitivity": target_sensitivity,              # re-explains once per other class
    "data_randomization": data_randomization,              # needs against=<run on random labels>
    # Covariate complexity, Compactness
    "covariate_regularity": covariate_regularity,
    "size": size,
    # Coherence
    "localisation": localisation,
}
