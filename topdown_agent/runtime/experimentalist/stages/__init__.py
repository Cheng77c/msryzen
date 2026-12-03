"""Six-stage sub-roles for the cycle loop.

STUB for Phase P4. See design §5.2.

Each stage = independent LLM call + structured output:
- gap.py        — (1) Gap Identification
- hypothesize.py— (2) Hypothesis Formulation
- design.py     — (3) Experiment Design
- acquire.py    — (4) Acquisition (cost-vs-info ranking)
- execute.py    — (5) Execution (JobManager wrapper, non-LLM)
- reflect.py    — (6) Belief Update (scratch ops, cycle summary)

Engineering version: prompts are fixed markdown in ../prompts/.
Research version (Auto-Experimentalist proposal): (2)(3)(4) prompts become
evolvable via reflective update — code skeleton unchanged.
"""
