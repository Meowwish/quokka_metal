# Fixed old stellar population sources

> **Status: beta.** This module has not been used in a published science application. Its
> numerical contracts are tested with synthetic validation inputs; no physical population or
> response is selected or qualified.

This page describes the response tables of the continuous return of a simple stellar population
(SSP). No particle type or source operator uses them yet; the tables, their validation and the
importer of an external response are tested on their own by the `SSPResponse` problem.

## Response interface

A response table (`src/particles/ssp_response.hpp`) gives, on age and metallicity nodes, cumulative
returned mass and isotope ejecta per unit SSP birth mass:

```text
F_mass(a, Z)  total returned gas mass / M_birth   (dimensionless, in [0, 1])
F_i(a, Z)     ejected mass of isotope i / M_birth (total ejecta, not net yield)
dM   = M_birth * [F_mass(a_end, Z) - F_mass(a_begin, Z)]
dM_i = M_birth * [F_i(a_end, Z)    - F_i(a_begin, Z)]
```

Interpolation is linear in age, then in Z; increments are integrals of the per-segment slopes, not
differences of two cumulative values. Queries outside the closed age/Z domain are errors (no
extrapolation or clamping); a one-node Z table accepts only that exact metallicity. Validation
rejects decreasing curves, `F_mass` outside `[0, 1]`, negative isotope tables, isotope sums above
`F_mass` and per-segment isotope increments above the mass increment.

Two models exist, each requested explicitly under a parameter prefix (any other or no model aborts
with "No production SSP return response has been selected"):

* `<prefix>.model = "synthetic_piecewise_linear"` with
  `<prefix>.allow_synthetic_validation_model = 1`; its node values are test numbers;
* `<prefix>.model = "external_death_time_response"` (next section).

## External death-time response

An external response gives `F_mass` and the isotope ejecta of the AGB channel per unit SSP birth
mass, released at stellar death, on its own age nodes at **one metallicity**; the first node is the
initial processed age with `F(a0) = 0`. All three inputs are required:

| Parameter | Meaning |
|---|---|
| `<prefix>.external.file` | Path of the export, read on the I/O rank and broadcast |
| `<prefix>.external.file_fnv1a64` | Unsigned decimal FNV-1a 64 of the exact file bytes (a pin against accidental substitution, not a cryptographic check) |
| `<prefix>.external.acknowledge_qualification` | The file's `physical_qualification`, repeated exactly |

Before any value is used, the importer checks the pin, strict JSON without duplicate keys, the
format and its semantic declarations, provenance and qualification, empty age jumps, and the budget
and monotonicity of the **whole** table, untracked species included. Tracked isotopes are then
selected by case-insensitive name; a missing one is an error, never filled with zeros. `blocked`
exports are rejected; `synthetic_validation_only` and `declared_complete_unverified` are the
exporting tool's labels, not a physical certification. The pin and the acknowledgement enter the
model hash. A synthetic export is in `scripts/old_ssp/tests/fixtures/external_response/`.

## Validation

`SSPResponse` runs without hydro, on one and two ranks and with floating-point traps:

* `synthetic` mode: the piecewise-linear table against a hard-coded oracle, increments over
  sub-intervals, domain errors and validation failures of deliberately broken tables;
* `external` mode: the synthetic export against closed-form node values, the input pin, the
  projection onto the tracked isotopes, and rejection of mutated documents.

```bash
quokka build -d 3d SSPResponse
quokka run -d 3d --filter '^SSPResponse'
```
