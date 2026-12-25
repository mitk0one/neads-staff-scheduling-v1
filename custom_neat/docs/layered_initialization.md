# Layered hidden initialization extension

Implemented for the nurse scheduling Custom NEAT integration.

## Why this exists

The original custom NEAT initialization treated `num_hidden` only as initial hidden **width**. If `num_hidden > 0`, hidden nodes were created as one flat hidden pool and `full` / `partial` initial connectivity wired them as:

```text
inputs -> hidden -> outputs
```

This made all initial genomes start with the same broad one-hidden-stage pattern, although weights and partial connections could still differ.

The layered initialization extension keeps the same graph-based NEAT logic, but adds optional control over the initial hidden **depth**.

## New `[DefaultGenome]` options

```ini
num_hidden = 0
initial_hidden_layers = 1
initial_hidden_layer_mode = fixed
initial_hidden_layers_min = 1
initial_hidden_layers_max = 1
initial_hidden_distribution = balanced
```

### `num_hidden`

Total number of hidden nodes created in each newly initialized genome.

### `initial_hidden_layers`

Fixed number of hidden stages used when:

```ini
initial_hidden_layer_mode = fixed
```

Example:

```ini
num_hidden = 12
initial_hidden_layers = 3
initial_hidden_distribution = balanced
```

creates an initial backbone like:

```text
inputs -> H1 -> H2 -> H3 -> outputs
```

with hidden nodes split approximately as `4 / 4 / 4`.

### `initial_hidden_layer_mode`

Supported values:

```ini
fixed
random_per_genome
```

`fixed` means every newly initialized genome uses `initial_hidden_layers`.

`random_per_genome` means every newly initialized genome samples its initial depth uniformly from:

```ini
initial_hidden_layers_min ... initial_hidden_layers_max
```

This allows different genomes in the initial population to start with different depths.

### `initial_hidden_layers_min` / `initial_hidden_layers_max`

Inclusive depth bounds used only when:

```ini
initial_hidden_layer_mode = random_per_genome
```

If the sampled/requested layer count is larger than `num_hidden`, the effective layer count is capped so there are no empty hidden layers.

### `initial_hidden_distribution`

Supported values:

```ini
balanced
random
```

`balanced` splits `num_hidden` as evenly as possible across layers.

`random` samples a random positive split, so genomes can differ in layer widths even when they use the same depth.

## Connectivity behavior

For `initial_connection = full` or `full_nodirect`, hidden wiring is generalized from:

```text
inputs -> H -> outputs
```

to:

```text
inputs -> H1 -> H2 -> ... -> Hn -> outputs
```

For `full_direct`, the same hidden backbone is used, plus direct input-to-output skip connections.

For `partial`, `partial_nodirect`, and `partial_direct`, the same connection pool is created first, then sampled using the configured partial fraction.

The extension does not add hidden-to-hidden skip connections between non-adjacent hidden layers at initialization. Those can still evolve later through mutation.

## Backward compatibility

The defaults preserve old behavior:

```ini
initial_hidden_layers = 1
initial_hidden_layer_mode = fixed
initial_hidden_distribution = balanced
```

With these defaults, existing configs behave as before.

The new layer assignment is only used during initial genome construction. It is not stored as a new gene type. After initialization, genomes remain normal NEAT graphs, and existing reporters infer layers/depth from the active graph structure.

## Suggested HPO usage

Optional HPO search-space entries are supported through either aliases or full `Section.option` syntax:

```ini
;DefaultGenome.num_hidden = categorical 0 4 8 16 24
;DefaultGenome.initial_hidden_layer_mode = categorical fixed random_per_genome
;DefaultGenome.initial_hidden_layers = categorical 1 2 3
;DefaultGenome.initial_hidden_layers_min = categorical 1
;DefaultGenome.initial_hidden_layers_max = categorical 2 3 4
;DefaultGenome.initial_hidden_distribution = categorical balanced random
```

A conservative first HPO experiment could tune only:

```ini
DefaultGenome.num_hidden = categorical 0 4 8 16 24
DefaultGenome.initial_hidden_layers = categorical 1 2 3
```

Then add `random_per_genome` after verifying runtime and stability.
