# R version of beetles.jl, through the R interface (R/ in this repository).
#
#     Rscript examples/beetles.R
library(CooccurrenceRegression)
library(posterior)

raw <- read.csv(file.path("examples", "data", "beetles.csv"), header = FALSE, skip = 2)
guild <- raw[[2]]
biomass <- raw[[3]]
transects <- as.matrix(raw[, 4:24]) > 0
# a species is present at an altitude if it was caught in any of its three transects
Y <- t(sapply(seq(1, 21, by = 3), function(i) apply(transects[, i:(i + 2)], 1, any)))

biomass_dist <- trait_distance(biomass)
guild_dist <- trait_distance(guild)

gower_fit <- cooccurrence_regression(standardise(gower_distance(guild, biomass)), Y,
                                     drop_lambda = TRUE, seed = 321)
X1 <- standardise(biomass_dist)
interaction_fit <- cooccurrence_regression(list(X1, guild_dist, X1 * guild_dist), Y,
                                           drop_lambda = TRUE, seed = 321)
within_fit <- cooccurrence_regression(standardise(biomass_dist, guild), Y, g = guild,
                                      pooled = TRUE, drop_lambda = TRUE, seed = 321)

for (fit in list(Gower = gower_fit, Interaction = interaction_fit, "Within guild" = within_fit)) {
  print(summarise_draws(fit))
}
