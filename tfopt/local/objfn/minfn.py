"""Differentiable transcription-factor model.

Originally implemented by Julius Normann.
This version has been modified and optimized
for consistency & speed in submodules by Abhinav Mishra.

The standalone implementation uses JAX float64 and shared clipped predictions.
"""
import jax
import jax.numpy as jnp

def compute_predictions(x, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                        beta_start_indices, num_psites):
    x = jnp.asarray(x, dtype=jnp.float64)
    protein = jnp.asarray(tf_protein_matrix, dtype=jnp.float64)[:, :T_use]
    sites = jnp.asarray(psite_tensor, dtype=jnp.float64)[:, :, :T_use]
    starts = jnp.asarray(beta_start_indices, dtype=jnp.int32) + n_genes * n_reg
    counts = jnp.asarray(num_psites, dtype=jnp.int32)
    effect = x[starts, None] * protein
    # Static padded site dimension; masking protects variable-length beta groups.
    for k in range(sites.shape[1]):
        indices = jnp.minimum(starts + k + 1, x.shape[0]-1)
        effect = effect + jnp.where((k < counts)[:, None], x[indices, None] * sites[:, k, :], 0.)
    regs = jnp.asarray(regulators, dtype=jnp.int32)
    selected = effect[jnp.maximum(regs, 0)]
    alpha = x[:n_genes*n_reg].reshape(n_genes, n_reg)
    prediction = jnp.sum(jnp.where((regs >= 0)[..., None], alpha[..., None] * selected, 0.), axis=1)
    return jnp.clip(prediction, 0., None)

def objective_(x, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
               beta_start_indices, num_psites, loss_type, lam1=1e-6, lam2=1e-6):
    pred = compute_predictions(x, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes, beta_start_indices, num_psites)
    residual = jnp.asarray(expression_matrix, dtype=jnp.float64)[:, :T_use] - pred
    squared = residual ** 2
    terms = jax.lax.switch(jnp.asarray(loss_type, dtype=jnp.int32),
        (lambda: squared, lambda: jnp.abs(residual),
         lambda: 2*(jnp.sqrt(1+squared)-1), lambda: jnp.log1p(squared),
         lambda: jnp.arctan(squared), lambda: squared, lambda: squared))
    beta = jnp.asarray(x, dtype=jnp.float64)[n_genes*n_reg:]
    regularization = jnp.where(loss_type == 5, lam1*jnp.sum(jnp.abs(beta)) + lam2*jnp.dot(beta,beta),
                              jnp.where(loss_type == 6, lam1*jnp.dot(beta,beta), 0.))
    return jnp.mean(terms) + regularization

def objective_wrapper(x, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                      beta_start_indices, num_psites, loss_type):
    return objective_(x, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                      beta_start_indices, num_psites, loss_type)
