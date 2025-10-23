#Code that generates Figure 5a, 5b, 6b and disaggregated Figure 1, 2b of the paper 

import matplotlib
matplotlib.use('Agg')
import jax
from jax import lax
import jax.numpy as jnp
import jax.random as jrandom
from generate_jax import generate_points_mixture_jax
from generate_centroid_manif import generate_centroid_manifold
import os
from matplotlib import pyplot as plt
import pandas as pd
import seaborn as sns

# Define constants of the problem
dim = 5
z0 = jnp.zeros(dim).at[dim - 1].set(1)
z1 = jnp.zeros(dim).at[0].set(-1)
L = 30

# Linear attention head
def H_lin(mu, lambda_val, points):
    a = jnp.dot(mu, points[0])
    inner = points @ mu
    b = points.T @ inner
    return (2 / L) * lambda_val * a * b

# Risk definitions
def single_sample_risk(m0, m1, lambda_val, reg3, points):
    H_sum = H_lin(m0, lambda_val, points) + H_lin(m1, lambda_val, points)
    X1 = points[0]
    diff = X1 - H_sum
    return jnp.linalg.norm(diff) ** 2 + reg3 * (jnp.dot(m0, X1) ** 2) * (jnp.dot(m1, X1) ** 2)

def full_risk(m0, m1, lambda_val, reg3, batch):
    return jnp.mean(jax.vmap(single_sample_risk, in_axes=(None, None, None, None, 0))(m0, m1, lambda_val, reg3, batch))

def loss(params, lambda_val, reg3, batch):
    mu0, mu1 = params
    return full_risk(mu0, mu1, lambda_val, reg3, batch)

loss = jax.jit(loss)

# Riemannian SGD update
def update(params, reg3, lr, batch,sigma):
    lambda_v = lax.select(sigma > 0.5, 0.2, 0.6) #Choice of lambda_v
    loss_val, grads = jax.value_and_grad(loss)(params, lambda_v, reg3, batch)
    mu0, mu1 = params
    M0 = jnp.eye(dim) - jnp.outer(mu0, mu0)
    M1 = jnp.eye(dim) - jnp.outer(mu1, mu1)
    t0 = mu0 - lr * M0 @ grads[0]
    t1 = mu1 - lr * M1 @ grads[1]

    # Normalize and orthogonalize
    t0 = t0 / jnp.linalg.norm(t0)
    t1 = t1 - jnp.dot(t1, t0) * t0
    t1 = t1 / jnp.linalg.norm(t1)

    return (t0, t1), loss_val, grads

update = jax.jit(update)

# Training configurations
sigma_list = [0, 0.3, 1.0]
on_manifold_list = [0, 1]
n_runs = 10
num_iterations = 10001
batch_size = 256
lr = 0.01

# Ensure results directory exists
os.makedirs('main_experiments/results', exist_ok=True)

for sigma in sigma_list:
    for on_manifold in on_manifold_list:
        logs = {"Run": [], "Iterations": [], "Distance": []}
        key = jrandom.PRNGKey(0)
        run_subkeys = jrandom.split(key, n_runs)

        for run in range(n_runs):
            key, sk0, sk1 = jrandom.split(run_subkeys[run], 3)
            if on_manifold:
                mu0, mu1 = generate_centroid_manifold(z0, z1, sk0, sk1, dim)
                reg3 = 0.0
            else:
                mu0 = jrandom.normal(sk0, (dim,))
                mu0 = mu0 / jnp.linalg.norm(mu0)
                mu1 = jrandom.normal(sk1, (dim,))
                mu1 = mu1 - jnp.dot(mu1, mu0) * mu0
                mu1 = mu1 / jnp.linalg.norm(mu1)
                reg3=lax.select(sigma > 0.1, 0.2, 0.1)
            params = (mu0, mu1)

            for i in range(num_iterations):
                key, subkey = jrandom.split(key)
                batch = generate_points_mixture_jax(L, sigma, dim, batch_size, subkey)
                params, loss_val, grads = update(params, reg3, lr, batch,sigma)

                # Compute RMSE
                d1 = jnp.minimum(jnp.linalg.norm(params[0] - z0)**2,
                                 jnp.linalg.norm(params[0] + z0)**2)
                d1 += jnp.minimum(jnp.linalg.norm(params[1] - z1)**2,
                                  jnp.linalg.norm(params[1] + z1)**2)
                d2 = jnp.minimum(jnp.linalg.norm(params[0] - z1)**2,
                                 jnp.linalg.norm(params[0] + z1)**2)
                d2 += jnp.minimum(jnp.linalg.norm(params[1] - z0)**2,
                                  jnp.linalg.norm(params[1] + z0)**2)
                dist = jnp.sqrt(jnp.minimum(d1, d2)) 

                if i%5000==0:
                    print(f'On manifold:{on_manifold}, Sigma: {sigma}, Run:{run+1}/{n_runs}, Iteration:{i}/{num_iterations-1}')

                logs["Run"].append(run + 1)
                logs["Iterations"].append(float(i+1))
                logs["Distance"].append(float(dist))

        # Create DataFrame and plot
        df = pd.DataFrame(logs)
        plt.figure(figsize=(35, 20))
        sns.set_context("notebook", font_scale=8.5)
        sns.lineplot(
            df,
            x="Iterations",
            y="Distance",
            linewidth=3.0,
        )
        plt.tight_layout()
        plt.yscale('log')
        plt.grid(True)

        suffix = "manifold" if on_manifold else ""
        fname = f"main_experiments/results/plot_linear_{suffix}_iters_{sigma}.pdf".replace('__', '_')
        plt.savefig(fname, format="pdf", bbox_inches="tight")
        plt.close()