# Decision: Bind the Libxc Slater exchange initializer

Status: implemented
Date: 2026-11-29

## Problem

Libxc 7.0.0 registers `LDA_X` without external parameters, but its C
initializer sets `alpha`. The automatic Maple path lacked that binding. This
blocked ordinary full-range hybrid compositions despite a working specialized
LDA/B3LYP provider. For B3LYP3 and mB3LYP-RC04 it also split the graph across
the curated and bulk provenance domains.

## Decision

Extract the fixed alpha from the pinned `LDA_X` initializer and validate both
spin layouts against Libxc. Let the existing rational composition generator
register complete electronic recipes. Keep the curated provider precedence and
the separate exchange coefficient; do not project variants onto B3LYP or treat
the shared Maple file as evidence for the Xalpha/Rae parameter setters.

## Boundaries

This does not change the rejection of negative component weights, add a
range-separated/nonlocal lowerer, or admit an unavailable correction. The
initializer matcher is deliberately narrow: new C parameter semantics require
their own bindings and independent reference cases, not a guessed default.
