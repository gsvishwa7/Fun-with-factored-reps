"""Corrected noisy channel (paper Eq. 33) for independent factors.

The published FactoredGenerativeProcess samples a noisy token and then updates the factor states with that
noisy token. Eq. 33 instead corrupts only the observation: the factors evolve with the clean token.
Here the clean factors are simulated and each emitted token is replaced, with probability eps, by a uniformly
random OTHER token, exactly as Eq. 33 is printed (and as in bsg). The repo's blur matrix instead allows the
replacement to be the same token; that channel is Eq. 33 with eps rescaled by (V - 1) / V.
Pure noise is eps = (V - 1) / V (V = 432 joint tokens for the paper's five factors, 27 for three Mess3); at eps = 1
the observed token is never the clean one. Any number of independent factors works (the spec decides).

Runs trained before this change used the any-token channel: such a run at eps is Eq. 33 at eps * (V - 1) / V.

States returned when return_all_states=True are the marginals of the exact joint Bayesian posterior given the
NOISY tokens (the observer's beliefs), not the hidden clean states, because run.py uses them as regression
targets. The observation distribution of those marginals is the factored-optimal one, so the "optimal loss"
run.py prints for this process is the factored optimum (within 2e-4 nats of the Bayes optimum).
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp

from fwh_core.generative_processes.builder import build_matrices_from_spec
from fwh_core.generative_processes.factored_generative_process import FactoredGenerativeProcess
from fwh_core.generative_processes.structures import IndependentStructure


class Eq33Process(FactoredGenerativeProcess):
    """Independent factors observed through a memoryless noisy channel."""

    def _one(self, i):
        if self.component_types[i] == "ghmm":
            return self.normalizing_eigenvectors[i][0]
        return jnp.ones(self.initial_states[i].shape[0], dtype=self.initial_states[i].dtype)

    def _num_tokens(self):
        return math.prod(t.shape[1] for t in self.transition_matrices)  # static, so usable while tracing

    def _filter(self, tokens):
        """Marginals of the exact joint posterior before each token (joint state kept as an n-way tensor)."""
        n = len(self.initial_states)
        ones = [self._one(i) for i in range(n)]
        net = [self.transition_matrices[i][0].sum(0) for i in range(n)]

        def apply(state, mats):
            for i, m in enumerate(mats):
                state = jnp.moveaxis(jnp.tensordot(state, m, axes=([i], [0])), -1, i)
            return state

        def marginals(state):
            out = []
            for i in range(n):
                r = state
                for m in reversed(range(n)):
                    if m != i:
                        r = jnp.tensordot(r, ones[m], axes=([m], [0]))
                out.append(r)
            return tuple(out)

        # repo initial states are not all normalized (tom_quantum starts at [1,0,0] with one-vector [3,0,0])
        start = [s / (s @ ones[i]) for i, s in enumerate(self.initial_states)]
        joint = start[0]
        for s in start[1:]:
            joint = jnp.tensordot(joint, s, axes=0)

        # Eq. 33: T_obs(x) = (1 - eps) T(x) + eps / (V - 1) * sum_{y != x} T(y) = keep * T(x) + spread * T_net
        v = self._num_tokens()
        spread = self.noise_epsilon / (v - 1)
        keep = 1 - self.noise_epsilon - spread

        def step(j, tok):
            ids = self.encoder.token_to_tuple(tok)
            new = keep * apply(j, [self.transition_matrices[i][0][ids[i]] for i in range(n)]) + spread * apply(j, net)
            total = marginals(new)[0] @ ones[0]
            return new / total, marginals(j)

        _, states = jax.lax.scan(step, joint, tokens)
        return states

    @eqx.filter_vmap(in_axes=(None, 0, 0, None, None))
    def generate(self, state, key, sequence_len, return_all_states):
        def step(st, k):
            k_tok, k_flip, k_rand = jax.random.split(k, 3)
            subs, new = [], []
            for i, kk in enumerate(jax.random.split(k_tok, len(st))):
                t, one = self.transition_matrices[i][0], self._one(i)
                probs = jnp.maximum(st[i] @ t @ one, 0.0)
                z = jax.random.categorical(kk, jnp.log(probs))
                s = st[i] @ t[z]
                new.append(s / (s @ one))
                subs.append(z)
            clean = self.encoder.tuple_to_token(tuple(subs))
            v = self._num_tokens()
            other = (clean + jax.random.randint(k_rand, (), 1, v)) % v  # uniformly random token other than clean
            noisy = jnp.where(jax.random.uniform(k_flip) < self.noise_epsilon, other, clean)
            return tuple(new), noisy

        final, tokens = jax.lax.scan(step, state, jax.random.split(key, sequence_len))
        return (self._filter(tokens), tokens) if return_all_states else (final, tokens)


def build_eq33_process_from_spec(structure_type, spec, noise_epsilon=0.0, device=None):
    """Same signature and spec as build_factored_process_from_spec, for independent factors only."""
    assert structure_type == "independent"
    types, mats, norms, init = build_matrices_from_spec(spec)
    return Eq33Process(
        component_types=types,
        transition_matrices=mats,
        normalizing_eigenvectors=norms,
        initial_states=init,
        structure=IndependentStructure(),
        noise_epsilon=noise_epsilon,
    )
