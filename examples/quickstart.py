"""The README's quick start: simulate a study, align its streams, run four analyses."""
import warnings

import precisionwear as pw
from precisionwear import align, coupling, intervention, longitudinal

warnings.simplefilter("ignore")

sim = pw.simulate_study(pw.simulate.demo_config(n_subjects=8))   # Study + planted truth
study = sim.study

align.align(study, rules={"HRV_RMSSD": "previous_night"}, add=True)

table = pw.available_analyses(study)
print(f"{int(table.ok.sum())} of {len(table)} analyses available for this design")

g = longitudinal.gtheory(study, ("fnirs", "NBack", "hbo_beta/task"))
print(f"reliability of change R_c = {g.Rc:.2f}, of differences R_1F = {g.R1F:.2f}")

c = coupling.coupling(study, "fnirs:hbo_beta/task/dlPFC", "ema:happy")
row = c.table.iloc[0]
print(f"dlPFC ~ happy: within-person {row.beta_within:+.2f} (p={row.p_within:.3g}), "
      f"between-person {row.beta_between:+.2f}")

print(intervention.design_diagnostic(study).message)
