# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD RDNA TIR implementation catalogs."""

from flagmega.codegen.triton.catalogs.platforms.amd.gfx1151 import gfx1151_catalog as gfx1151_catalog
from flagmega.codegen.triton.catalogs.platforms.amd.gfx1201 import gfx1201_catalog as gfx1201_catalog

__all__ = ["gfx1151_catalog", "gfx1201_catalog"]
