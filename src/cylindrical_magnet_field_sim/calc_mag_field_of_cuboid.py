'''
Marcel van den Broek 
04-12-2026

Implementation of Eqs. (5)-(7) of the paper:
R. Engel-Herbert and T. Hesjedal, "Calculation of the magnetic stray field of a uniaxial
magnetic domain", J. Appl. Phys. 97, 074504 (2005).

Conventions of the paper (NOT those of the cylinder script):
    - magnetization along +y:  M = M0 e_y
    - the equations give H; B = mu0 (H + M), with M = 0 outside the magnet
Here M0 = Br / mu0, so the result in Tesla only depends on Br and length ratios.
'''

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

MU0 = 4e-7 * np.pi


def H_paper(x, y, z, xb, yb, zb, M0):
    '''Eqs. (5), (6), (7): H = (Hx, Hy, Hz) in A/m for M0 in A/m. Works on scalars and numpy arrays.
    Sum over k, l, m in {1, 2} with X = x + (-1)^k xb, Y = y + (-1)^l yb, Z = z + (-1)^m zb.'''
    x, y, z = (np.asarray(q, dtype=float) for q in (x, y, z))
    Hx = np.zeros(np.broadcast(x, y, z).shape)
    Hy = np.zeros_like(Hx)
    Hz = np.zeros_like(Hx)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in (1, 2):
            for l in (1, 2):
                for m in (1, 2):
                    X = x + (-1) ** k * xb
                    Y = y + (-1) ** l * yb
                    Z = z + (-1) ** m * zb
                    R = np.sqrt(X**2 + Y**2 + Z**2)
                    s = (-1) ** (k + l + m)
                    # Eq. (5)
                    Hx += s * np.log(Z + R)
                    # Eq. (6)
                    Hy += s * (Y * X) / (np.abs(Y) * np.abs(X)) \
                          * np.arctan(np.abs(X) * Z / (np.abs(Y) * R))
                    # Eq. (7)
                    Hz += s * np.log(X + R)
    pref = M0 / (4 * np.pi)
    return pref * Hx, -1*pref * Hy, pref * Hz


def field(x, y, z, xb, yb, zb, Br):
    '''B in Tesla: B = mu0 (H + M). Br = mu0 M0 is the remanence.'''
    M0 = Br / MU0
    Hx, Hy, Hz = H_paper(x, y, z, xb, yb, zb, M0)
    # inside the material M is included. M only has an y-component hence that is where it's added.
    inside = (np.abs(x) < xb) & (np.abs(y) < yb) & (np.abs(z) < zb)
    return MU0 * Hx, MU0 * Hy + np.where(inside, Br, 0.0), MU0 * Hz


def field_along_y(y, xb, yb, zb, Br):
    '''Independent check: closed form on the magnetization axis (x = z = 0), outside (y > yb).'''
    d1, d2 = y - yb, y + yb
    with np.errstate(divide="ignore"):   # at y = yb: arctan(inf) = pi/2 is the correct limit
        return Br / np.pi * (np.arctan(xb * zb / (d1 * np.sqrt(xb**2 + zb**2 + d1**2)))
                             - np.arctan(xb * zb / (d2 * np.sqrt(xb**2 + zb**2 + d2**2))))


def test_table_I():
    '''Table I of the paper: (xb, yb, zb) = (4, 10, 2), "remanent magnetization 796 kA/m".
    The tabulated values correspond to mu0*M0 = 1 T exactly (1/mu0 = 795.77 kA/m);
    with M0 = 796 kA/m literally every value is 0.028 % higher.'''
    xb, yb, zb = 4., 10., 2.
    table = [((1.1, 1.1, 1.1), (112.814, 59.737, 86.680)),
             ((2, 2, 2), (7.268, 8.330, 3.892)),
             ((10, 10, 10), (39.413e-3, 58.473e-3, 19.740e-3)),
             ((1.1, 1.1, 0), (180.916, 114.796, 0)),
             ((2, 2, 0), (8.400, 9.935, 0)),
             ((10, 10, 0), (42.985e-3, 65.197e-3, 0))]
    print("Table I (mT), Br = 1 T:")
    for (fx, fy, fz), ref in table:
        B = field(fx * xb, fy * yb, fz * zb, xb, yb, zb, 1.0)
        print(f"    ({fx}xb, {fy}yb, {fz}zb): ours " + ", ".join(f"{1e3 * float(b):.6g}" for b in B)
              + "   paper " + ", ".join(f"{q:.6g}" for q in ref))


def plot_field(xb, yb, zb, Br, z0=0.0, extent=50., n=300):
    '''|B| in the x-y plane at z = z0 (contains the magnetization axis), plus field lines.'''
    xs = np.linspace(-extent, extent, n)
    ys = np.linspace(-extent, extent, n)
    X, Y = np.meshgrid(xs, ys)
    Bx, By, Bz = field(X, Y, np.full_like(X, z0), xb, yb, zb, Br)
    Bmag = np.sqrt(Bx**2 + By**2 + Bz**2) * 1e3
    n_bad = np.count_nonzero(~np.isfinite(Bmag))
    if n_bad:
        print(f"plot: {n_bad} grid points undefined in the printed equations (nan/inf)")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.pcolormesh(X, Y, Bmag, norm=LogNorm(vmin=1, vmax=np.nanmax(Bmag[np.isfinite(Bmag)])),
                       cmap="magma", shading="auto")
    fig.colorbar(im, ax=ax, label="|B| [mT]")
    ax.streamplot(xs, ys, Bx, By, color="white", linewidth=0.6, density=1.2, arrowsize=0.7)
    cs = ax.contour(X, Y, Bmag, levels=[5, 10, 20, 50, 100, 200, 500], colors="k", linewidths=0.5, alpha=0.6)
    ax.clabel(cs, fmt="%g mT", fontsize=7)
    ax.add_patch(Rectangle((-xb, -yb), 2 * xb, 2 * yb, fill=False, edgecolor="cyan", linewidth=1.5))
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]  (magnetization direction)")
    ax.set_title(f"|B| of cuboid magnet (Engel-Herbert & Hesjedal), z = {z0} mm")
    ax.set_aspect("equal")

    def mark_point(x0, y0, label_y=None):
        bx, by, bz = field(x0, y0, z0, xb, yb, zb, Br)
        B0 = np.sqrt(bx**2 + by**2 + bz**2) * 1e3
        ax.plot(x0, y0, "o", color="cyan", markersize=5, markeredgecolor="k")
        ax.annotate(f"|B| = {float(B0):.1f} mT\nx = {x0} mm, y = {label_y if label_y else y0} mm",
                    xy=(x0, y0), xytext=(5, 30), textcoords="offset points", fontsize=8,
                    bbox={"boxstyle": "round", "fc": "white"},
                    arrowprops={"arrowstyle": "-", "color": "white", "lw": 0.8}, zorder=5)

    eps = 1e-6 * yb   # the printed Eq. (6) is undefined ON the face y = yb: evaluate just above, as the paper does
    mark_point(0.0, yb + eps, label_y=f"{yb} (+1e-6 yb)")
    mark_point(-xb - 30, 0.0)
    mark_point(0.0, yb + 30)

    plt.tight_layout()
    # plt.savefig("magnetic_field_of_cuboid_paper.png", dpi=150)
    plt.show()


def main():
    Br = 1.48     # [Tesla] magnetic remanence (N52)
    xb = 9.525    # [mm] half side length along x
    yb = 6.35     # [mm] half side length along y = magnetization direction (half height)
    zb = 9.525    # [mm] half side length along z

    # surface field: the printed equations are undefined exactly at y = yb, so step just outside
    eps = 1e-6 * yb
    Bx, By, Bz = field(0, yb, 0, xb, yb, zb, Br)
    print(f"Exactly on the top face, printed equations: By = {float(By)}")
    Bx, By, Bz = field(0, yb + eps, 0, xb, yb, zb, Br)
    print(f"Top face (y = yb + 1e-6 yb): By = {float(By):.5f} T, axis formula {field_along_y(yb, xb, yb, zb, Br):.5f} T")

    _, By, _ = field(0, yb + 30, 0, xb, yb, zb, Br)
    print(f"30 mm above top face: By = {float(By):.5f} T, axis formula {field_along_y(yb + 30, xb, yb, zb, Br):.5f} T")

    Bx, By, Bz = field(xb + 30, 0, 0, xb, yb, zb, Br)
    print(f"30 mm from side face: Bx={float(Bx):.2e}, By={float(By):.5f}, Bz={float(Bz):.2e} T")

    test_table_I()
    plot_field(xb, yb, zb, Br, extent=50.)


if __name__ == "__main__":
    main()
