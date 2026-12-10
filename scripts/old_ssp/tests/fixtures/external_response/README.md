# External death-time response fixture (synthetic, engineering only)

`synthetic_death_time_response_450_600Myr.json` is a format `/1` export of the offline death-time response tool,
which is a separate, later change; its provenance block names that tool and the hash of the version that wrote it.
It is built from synthetic lifetime, yield and mass-return tables, and the exporting tool labels it
`synthetic_validation_only`. It is not a physical yield, lifetime or survival model.

## Uses

* **Importer contract** (no simulation): `src/problems/SSPResponse/`, `problem.mode = external`, on one and two ranks
  and with floating-point traps.

The exporting tool and the reproduction of this file from the synthetic tables are added with the offline response tools.

## Contents

* **Nodes.** Age nodes are 450, 500 and 600 Myr. The lifetime plateau at 400 Myr lies before the first node, so
  `age_jumps` is empty.
* **Isotopes.** he4, c12 and n14 at Z = 0.02.
* **Independent oracle.** The node values agree with closed-form IMF integrals over hand-derived death sets to a
  relative 2.2e-14; `testSSPResponse.cpp` holds them as literals.

## Pin

The runtime pin is the FNV-1a 64 of the exact file bytes (4,190 bytes): `7060213700752604833`. The SSPResponse test passes it
explicitly. The pin is not cryptographic.
Any change of the file bytes changes the pin, and a checkpoint that recorded another pin is refused on restart.
