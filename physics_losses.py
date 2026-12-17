# ==================================================================================================
# SPACE WEATHER PROJECT - PHYSICS-INFORMED LOSSES
# ==================================================================================================
#
# Three physical relations, checked on the data in this project:
#
#   gas  : P = c * n * kB * T          holds exactly in the data (c = 0.525, spread 0.5%)
#          residual = log10 P - log10 rho - log10 T                       (per cell)
#   divB : div B = dBx/dx + dBz/dz = 0 (d/dy = 0 in 2D)
#          small but not zero in the data (cell-averaged output, see paper Sec. 5.3)
#   ohm  : E = -V x B + J x B / (n e),  J = curl B / mu0
#          the Hall term reduces the typical Ex, Ez residual 5-7x, but finite differences are
#          noisy at sharp layers -> robust (Huber) loss
#
# RESIDUAL MATCHING: the loss pushes the prediction's residual towards the TRUE snapshot's residual,
#   L = Huber( (R(X_hat) - R(X_true)) / scale )
# instead of pushing it to zero. The data itself does not satisfy the relations exactly on this
# grid; forcing zero would fight the data (the paper saw the error grow when div B was pushed
# below the data's own level).
#
# Each residual is divided by a fixed scale (std of the true residual), set once with calibrate(),
# so the terms are comparable and the weights are easy to choose.
#
# All inputs are in PHYSICAL units, flat node order (B, N_grid, 12).
# ==================================================================================================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RE_M = 6371e3
MU0 = 4e-7 * np.pi
E_CHARGE = 1.602176634e-19


class PhysicsResiduals(nn.Module):
    def __init__(self, grid, features):
        super().__init__()
        self.idx = {f: features.index(f) for f in features}
        self.nz, self.nx = grid.nz, grid.nx
        fi = grid.flat_index
        xi, zi = fi // grid.nz, fi % grid.nz
        self.register_buffer("pix", torch.as_tensor(zi * grid.nx + xi, dtype=torch.long), persistent=False)

        # Cells where central differences are valid: the cell and its 4 neighbours are valid,
        # and it is not on the domain edge.
        m = grid.mask
        interior = np.zeros_like(m)
        interior[1:-1, 1:-1] = (m[1:-1, 1:-1] & m[2:, 1:-1] & m[:-2, 1:-1] & m[1:-1, 2:] & m[1:-1, :-2])
        self.register_buffer("interior", torch.as_tensor(interior), persistent=False)

        # Cell sizes and the constant of the Hall term.
        self.dx_m = float(np.diff(grid.x).mean() * RE_M)
        self.dz_m = float(np.diff(grid.z).mean() * RE_M)
        # Hall term in mV/m from: dB [nT per cell], B [nT], rho [1/cm^3], derivative per metre handled
        # by dividing the per-cell difference by the cell size inside hall().
        #   J x B / (n e) [V/m] = (curlB[nT/m]*1e-9 / mu0) * (B[nT]*1e-9) / (rho*1e6 * e)
        self.hall_const = 1e-9 * 1e-9 / (MU0 * 1e6 * E_CHARGE) * 1e3        # -> mV/m

        self.scales = {}

    # ---- helpers ----
    def _img(self, x, name):
        """One field as an image (B, nz, nx), zero outside the valid cells."""
        B = x.shape[0]
        img = x.new_zeros(B, self.nz * self.nx)
        img[:, self.pix] = x[:, :, self.idx[name]]
        return img.view(B, self.nz, self.nx)

    @staticmethod
    def _ddx(a):            # per cell
        out = torch.zeros_like(a)
        out[..., 1:-1] = 0.5 * (a[..., 2:] - a[..., :-2])
        return out

    @staticmethod
    def _ddz(a):            # per cell
        out = torch.zeros_like(a)
        out[..., 1:-1, :] = 0.5 * (a[..., 2:, :] - a[..., :-2, :])
        return out

    # ---- residuals ----
    def residuals(self, x_phys):
        """
        Returns raw residuals:
          gas  : (B, N)            in decades
          divB : (B, n_interior)   in nT per cell
          ohm  : (B, 3, n_interior) in mV/m  (x, y, z components)
        """
        x_phys = x_phys.float()
        i = self.idx
        gas = (torch.log10(x_phys[..., i["P"]].clamp_min(1e-30))
               - torch.log10(x_phys[..., i["rho"]].clamp_min(1e-30))
               - torch.log10(x_phys[..., i["T"]].clamp_min(1e-30)))

        Bx, By, Bz = (self._img(x_phys, n) for n in ("Bx", "By", "Bz"))
        vx, vy, vz = (self._img(x_phys, n) for n in ("vx", "vy", "vz"))
        Ex, Ey, Ez = (self._img(x_phys, n) for n in ("Ex", "Ey", "Ez"))
        rho = self._img(x_phys, "rho").clamp_min(1e-6)
        m = self.interior

        divB = self._ddx(Bx) * (self.dz_m / self.dx_m) + self._ddz(Bz)   # nT per cell (dz units)

        # -V x B in mV/m (km/s * nT * 1e-3)
        vxb_x = vy * Bz - vz * By
        vxb_y = vz * Bx - vx * Bz
        vxb_z = vx * By - vy * Bx
        # curl B with d/dy = 0, in nT per metre
        cx = -self._ddz(By) / self.dz_m
        cy = self._ddz(Bx) / self.dz_m - self._ddx(Bz) / self.dx_m
        cz = self._ddx(By) / self.dx_m
        # J x B / (n e) in mV/m
        k = self.hall_const / rho
        hall_x = k * (cy * Bz - cz * By)
        hall_y = k * (cz * Bx - cx * Bz)
        hall_z = k * (cx * By - cy * Bx)
        ohm = torch.stack([Ex + 1e-3 * vxb_x - hall_x,
                           Ey + 1e-3 * vxb_y - hall_y,
                           Ez + 1e-3 * vxb_z - hall_z], dim=1)
        return {"gas": gas, "divB": divB[:, m], "ohm": ohm[:, :, m]}

    @torch.no_grad()
    def calibrate(self, x_true_phys):
        """Set the scale of each residual = std of the TRUE residual over the given snapshots."""
        r = self.residuals(x_true_phys)
        self.scales = {"gas": r["gas"].std().item(), "divB": r["divB"].std().item(),
                       "ohm": r["ohm"].transpose(0, 1).reshape(3, -1).std(dim=1)}
        return self.scales

    def losses(self, x_hat_phys, x_true_phys):
        """Residual-matching Huber losses, one value per relation."""
        if not self.scales:
            raise RuntimeError("call calibrate() first")
        rh, rt = self.residuals(x_hat_phys), self.residuals(x_true_phys)
        ohm_scale = self.scales["ohm"].to(rh["ohm"].device)[None, :, None]
        return {
            "gas": F.smooth_l1_loss((rh["gas"] - rt["gas"]) / self.scales["gas"], torch.zeros_like(rh["gas"])),
            "divB": F.smooth_l1_loss((rh["divB"] - rt["divB"]) / self.scales["divB"], torch.zeros_like(rh["divB"])),
            "ohm": F.smooth_l1_loss((rh["ohm"] - rt["ohm"]) / ohm_scale, torch.zeros_like(rh["ohm"])),
        }
