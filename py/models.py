import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm

def validate_imo(imo_str):
    imo = str(imo_str).strip().upper().replace('IMO', '').strip()
    if len(imo) != 7 or not imo.isdigit():
        return False
    total = sum(int(imo[i]) * (7 - i) for i in range(6))
    return total % 10 == int(imo[6])

def compute_country_flow_stats(G):
    if not G.is_directed():
        raise TypeError("Graph must be directed (DiGraph).")

    rows = []
    for node in G.nodes():
        # Exclude self-loops
        in_edges  = [(u, v, d) for u, v, d in G.in_edges(node,  data=True) if u != v]
        out_edges = [(u, v, d) for u, v, d in G.out_edges(node, data=True) if u != v]

        in_tonnage  = [d.get("tonnage", 0) for _, _, d in in_edges]
        in_weight   = [d.get("weight",  0) for _, _, d in in_edges]
        out_tonnage = [d.get("tonnage", 0) for _, _, d in out_edges]
        out_weight  = [d.get("weight",  0) for _, _, d in out_edges]

        total_in_tonnage  = sum(in_tonnage)
        total_out_tonnage = sum(out_tonnage)
        total_in_ships    = sum(in_weight)
        total_out_ships   = sum(out_weight)

        def safe_std(x):
            return np.std(x, ddof=1) if len(x) > 1 else 0.0

        rows.append({
            "country":          node,
            "total_in_tonnage":  total_in_tonnage,
            "total_out_tonnage": total_out_tonnage,
            "net_tonnage":       total_in_tonnage - total_out_tonnage,
            "total_in_ships":    total_in_ships,
            "total_out_ships":   total_out_ships,
            "net_ships":         total_in_ships - total_out_ships,
            "mean_in_tonnage":   np.mean(in_tonnage)  if in_tonnage  else np.nan,
            "std_in_tonnage":    safe_std(in_tonnage)  if in_tonnage  else np.nan,
            "mean_out_tonnage":  np.mean(out_tonnage) if out_tonnage else np.nan,
            "std_out_tonnage":   safe_std(out_tonnage) if out_tonnage else np.nan,
            "n_in_edges":        len(in_edges),
            "n_out_edges":       len(out_edges),
            "mean_tonnage_per_ship_in":  total_in_tonnage  / total_in_ships  if total_in_ships  > 0 else np.nan,
            "mean_tonnage_per_ship_out": total_out_tonnage / total_out_ships if total_out_ships > 0 else np.nan,
        })

    return pd.DataFrame(rows).sort_values("total_in_tonnage", ascending=False)

def fit_age_model_nonhierarchical(df_model, min_n=3):
    d = df_model.copy()

    counts = d.groupby('flag')['age'].count()
    valid  = counts[counts >= min_n].index
    d      = d[d['flag'].isin(valid)].copy()

    flags      = d['flag'].astype('category')
    flag_idx   = flags.cat.codes.values
    flag_names = flags.cat.categories.tolist()
    n_flags    = len(flag_names)

    age = d['age'].values

    with pm.Model() as model:
        intercept = pm.Normal('intercept', mu=np.log(np.mean(age)), sigma=1)

        # Independent prior per flag — no pooling
        flag_effect = pm.Normal('flag_effect', mu=0, sigma=1, shape=n_flags)

        log_mu = intercept + flag_effect[flag_idx]

        obs = pm.Poisson('obs', mu=pm.math.exp(log_mu), observed=age)

        trace = pm.sample(2000, tune=1000, target_accept=0.92,
                          nuts_sampler='numpyro',
                          return_inferencedata=True, progressbar=True)

    return trace, flag_names, counts

def fit_tonnage_model_simple(df_model, min_n=3):
    d = df_model.dropna(subset=['gross_tonnage']).copy()
    d['gross_tonnage'] = d['gross_tonnage'].astype(float)
    d['log_tonnage'] = np.log(d['gross_tonnage'])

    counts = d.groupby('flag')['log_tonnage'].count()
    valid  = counts[counts >= min_n].index
    d      = d[d['flag'].isin(valid)].copy()

    flags      = d['flag'].astype('category')
    flag_idx   = flags.cat.codes.values
    flag_names = flags.cat.categories.tolist()
    n_flags    = len(flag_names)

    log_tonnage = d['log_tonnage'].values

    with pm.Model() as model:
        intercept   = pm.Normal('intercept', mu=np.mean(log_tonnage), sigma=1)
        flag_effect = pm.Normal('flag_effect', mu=0, sigma=1, shape=n_flags)
        sigma_obs   = pm.HalfNormal('sigma_obs', sigma=1)

        mu  = intercept + flag_effect[flag_idx]
        obs = pm.Normal('obs', mu=mu, sigma=sigma_obs, observed=log_tonnage)

        trace = pm.sample(2000, tune=1000, target_accept=0.92,
                          nuts_sampler='numpyro',
                          return_inferencedata=True, progressbar=True)

    return trace, flag_names, counts

def fit_age_model_with_tonnage(df_model, min_n=3):
    d = df_model.dropna(subset=['gross_tonnage']).copy()
    d['gross_tonnage'] = d['gross_tonnage'].astype(float)

    counts = d.groupby('flag')['age'].count()
    valid  = counts[counts >= min_n].index
    d      = d[d['flag'].isin(valid)].copy()

    flags      = d['flag'].astype('category')
    flag_idx   = flags.cat.codes.values
    flag_names = flags.cat.categories.tolist()
    n_flags    = len(flag_names)

    age    = d['age'].values
    log_gt = np.log1p(d['gross_tonnage'].values)

    with pm.Model() as model:
        intercept   = pm.Normal('intercept', mu=np.log(np.mean(age)), sigma=1)
        flag_effect = pm.Normal('flag_effect', mu=0, sigma=1, shape=n_flags)
        beta_gt     = pm.Normal('beta_gt', mu=0, sigma=0.5)

        log_mu = intercept + flag_effect[flag_idx] + beta_gt * log_gt

        obs = pm.Poisson('obs', mu=pm.math.exp(log_mu), observed=age)

        trace = pm.sample(2000, tune=1000, target_accept=0.92,
                          nuts_sampler='numpyro',
                          return_inferencedata=True, progressbar=True)

    return trace, flag_names, counts

def plot_nonhierarchical_results(trace, flag_names, counts, figsize=(11, 16), 
                                  title:str=None, x_label:str=None, 
                                  filename:str=None,
                                  exponentiate:bool=False,
                                  avg_value_lbl:float=None):
    samples = trace.posterior['flag_effect'].values.reshape(-1, len(flag_names))
    means   = samples.mean(axis=0)
    lo95    = np.percentile(samples, 2.5,  axis=0)
    hi95    = np.percentile(samples, 97.5, axis=0)
    lo50    = np.percentile(samples, 25,   axis=0)
    hi50    = np.percentile(samples, 75,   axis=0)

    if exponentiate:
        means, lo95, hi95, lo50, hi50 = [np.exp(x) for x in [means, lo95, hi95, lo50, hi50]]
        ref_line = 1.0
    else:
        ref_line = 0.0

    order   = np.argsort(means)
    means_s, lo95_s, hi95_s, lo50_s, hi50_s = [x[order] for x in
                                                 [means, lo95, hi95, lo50, hi50]]
    labels  = [flag_names[i].upper() for i in order]
    ns      = [counts.get(flag_names[i], 0) for i in order]

    fig, ax = plt.subplots(figsize=figsize, facecolor='white')
    y = np.arange(len(labels))

    for yi, (l95, h95, l50, h50, m) in enumerate(
            zip(lo95_s, hi95_s, lo50_s, hi50_s, means_s)):
        ax.hlines(yi, l95, h95, color='#9ecae1', linewidth=1.5, alpha=0.5, zorder=2)
        ax.hlines(yi, l50, h50, color='#2171b5', linewidth=4,   alpha=0.85, zorder=3)
        ax.scatter(m, yi, color='#fdd0a2', edgecolors='#1a1a2e',
                   linewidths=0.8, s=45, zorder=4)
        
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_handles = [
        Line2D([0], [0], color='#9ecae1', linewidth=1.5, alpha=0.5, label='95% CI'),
        Line2D([0], [0], color='#2171b5', linewidth=4,   alpha=0.85, label='50% CI'),
        plt.scatter([], [], color='#fdd0a2', edgecolors='#1a1a2e',
                    linewidths=0.8, s=45, label='Posterior mean'),
    ]
    ax.legend(handles=legend_handles, fontsize=11, framealpha=0.9,
              edgecolor='#cccccc', loc='lower right')

    ax.axvline(ref_line, color='#555555', linestyle='--', linewidth=1, zorder=1)
    if exponentiate and avg_value_lbl is not None:
        ax.text(ref_line, len(labels) - 0.3,
                avg_value_lbl,
                ha='center', va='bottom', fontsize=11,
                fontfamily='monospace', color='#555555',
                bbox=dict(fc='white', ec='none', alpha=0.7, pad=2))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{l}  (n={n})" for l, n in zip(labels, ns)],
                       fontsize=14, fontfamily='monospace')
    ax.set_xlabel(x_label, fontsize=18)
    ax.tick_params(axis='x', labelsize=14)
    ax.set_title(title, fontsize=20, fontweight='bold', fontfamily='monospace',
                 color='#1a1a2e', pad=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(f'../figs/{filename}.png', dpi=200, bbox_inches='tight', 
            pad_inches=0, facecolor='white')
    plt.show()