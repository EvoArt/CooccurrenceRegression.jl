# Python version of beetles.jl, through the Python interface (python/ in this repository).
#
#     python examples/beetles.py
import numpy as np
import pandas as pd
import arviz as az
import cooccurrence_regression as cr

raw = pd.read_csv("examples/data/beetles.csv", header=None, skiprows=2)
guild, biomass = raw[1], raw[2].astype(float)
transects = raw.iloc[:, 3:24].to_numpy() > 0
# a species is present at an altitude if it was caught in any of its three transects
Y = np.stack([transects[:, i:i + 3].any(axis=1) for i in range(0, 21, 3)])

biomass_dist = cr.trait_distance(biomass)
guild_dist = cr.trait_distance(guild)

gower_fit = cr.cooccurrence_regression(cr.standardise(cr.gower_distance(guild, biomass)), Y,
                                       drop_lambda=True, seed=321)
X1 = cr.standardise(biomass_dist)
interaction_fit = cr.cooccurrence_regression([X1, guild_dist, X1 * guild_dist], Y,
                                             drop_lambda=True, seed=321)
within_fit = cr.cooccurrence_regression(cr.standardise(biomass_dist, guild), Y, g=guild,
                                        pooled=True, drop_lambda=True, seed=321)

for name, fit in [("Gower", gower_fit), ("Interaction", interaction_fit), ("Within guild", within_fit)]:
    print(name)
    print(az.summary(cr.to_inference_data(fit)))
