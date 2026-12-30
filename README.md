## Someone please do this research if interested.

 TL;DR: Post-hoc interpretability has no ground truth, so we never really know if the explanations reflect what the NN is actually doing. Let's use the Internal Model Principle (IMP) from control theory as an a priori ground truth to quantitatively predict and score interpretability methods.

 
### Why?
• Current XAI has no ground truth: Methods like SAEs (projecting activations to sparse features) or Symbolic Policies (distilling NNs into equations) explain stuff, sure, but we can't verify if that's the true internal mechanism.

• RL XAI is mostly surface-level: Saliency maps (Greydanus et al., 2018) and SVERL (Beechey et al., 2023) just show what the agent looked at, not how it works, and are hard to verify (Atrey et al., 2020).

• Dynamics analysis lacks a baseline: Fixed-point/eigenvalue analysis (Sussillo & Barak, 2013) or finding limit cycles in RL policies (Li et al., 2026) uncover cool structures, but they don't compare them against a known ground truth.

### The Idea (IMP as Ground Truth):
1. According to control theory's Internal Model Principle (IMP), any controller that perfectly rejects a disturbance must contain an internal copy of that disturbance generator.
2. If this holds for NNs, an RL policy trained to reject a specific disturbance must have a model of that disturbance generator embedded inside it.
3. Since we mathematically know the exact disturbance generator beforehand, we can quantitatively predict what the interpretability tool should find before even looking inside the network—and actually score it.


Anyway, I'm too lazy to run the experiments myself. Might be total BS, might be a NeurIPS/ICML paper. Good luck. Please mail me. 
