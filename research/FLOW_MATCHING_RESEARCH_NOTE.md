# Flow-matching research note

Keep this separate from BharatDLM results. Continuous flow matching defines a probability path and vector field in a continuous state space; discrete flow matching instead specifies distributions over finite states and a probability velocity or transition process. CTMC diffusion uses a time-varying generator `Q_t` with nonnegative off-diagonal rates and rows summing to zero; its forward marginal satisfies `dp_t/dt = p_t Q_t` under row-vector convention.

Any proposed akshara path must specify (1) a valid state space and segmentation, (2) endpoint distributions, (3) forward transition kernel or generator, (4) a consistent conditional velocity/rate target derived from that path, and (5) a sampler with boundary behavior. Do not combine a linear probability interpolation target with an unrelated CTMC transition rate. An orthographic confusion graph could define allowed transitions, but it must be compared with existing structured/discrete diffusion work and validated against language-specific orthographic errors before claiming a distinct contribution.

This is a specification checklist only. No flow-matching implementation, derivation of a novel objective or feasibility experiment has been completed. Compare MDLM, MD4, SEDD, ReMDM, SCDD, XDLM and discrete flow matching in a sourced literature review before implementation.
