import calc_mag_field_of_cuboid as cub  # type: ignore
import calc_mag_field_of_cylinder as cyl  # type: ignore
import numpy as np


def main():
    # MAGNET PARAMETERS
    Br = 1.32       # [T] remanence, N42

    # cylinder, DC8-N42 (3/4" x 1/2"), magnetized along its axis (z)
    a = 9.525       # [mm] radius
    b = 6.35        # [mm] half height

    # block, magnetized along y, square cross-section in x-z (xb = zb)
    A_cyl = np.pi * a**2                 # [mm^2] flat face of the cylinder
    V_cyl = A_cyl * 2 * b                # [mm^3] Volume of cylinder
    side = np.sqrt(A_cyl)                # [mm] square side so that side^2 = pi a^2
    xb = zb = side / 2                   # [mm] half side lengths
    yb = V_cyl / (side**2) / 2           # [mm] half length along magnetization (equal volume)

    print("Input values")
    print(f"  Br = {Br} T (both)")
    print(f"  Cylinder: radius a = {a} mm, height 2b = {2*b} mm")
    print(f"  Block:    x = z = {2*xb:.4f} mm, y (magnetization) = {2*yb:.4f} mm")


    # field 30 mm from the pole face, on the magnetization axis 
    d = 30.0  # [mm]
    _, Bz_cyl = cyl.field(rho=0.0, z=b + d, b=b, a=a, Br=Br)
    Bz_cyl_axis = cyl.field_along_z(b + d, b, a, Br)
    _, By_blk, _ = cub.field(0.0, yb + d, 0.0, xb, yb, zb, Br)
    By_blk_axis = cub.field_along_y(yb + d, xb, yb, zb, Br)

    print(f"\nField on the magnetization axis, {d} mm from the pole face")
    print(f"  Cylinder: {1e3*Bz_cyl:.3f} mT   (axis formula {1e3*Bz_cyl_axis:.3f} mT)")
    print(f"  Block:    {1e3*float(By_blk):.3f} mT   (axis formula {1e3*By_blk_axis:.3f} mT)")
    print(f"  Block / cylinder = {float(By_blk) / Bz_cyl:.4f}")


if __name__ == "__main__":
    main()
