"""
apply_calibration.py
====================
Step 6 of the spatial alignment pipeline.

Prints the deployable values from spatial_calibration.json (runtime solution):

--ue5     Values for the Custom node of M_ZED_DepthReproject, the Details panel
          of ADepthReprojectionActor (rotation as Euler angles), the CG
          cameras (field of view, principal-point shift, and the CineCamera
          focal length with --sensor-width-mm) and the lens offset of
          BP_TrackerAnchor.
--point   Transforms one ZED camera-space point (metres, OpenCV axes) into
          Plate camera space.

Lens offset convention
----------------------
The location is the plate camera optical centre relative to the ZED left optical
centre, and the rotation turns the ZED's viewing direction into the plate camera's,
both in the ZED's local Unreal axes (X forward, Y right, Z up; centimetres,
degrees). It is computed as -R^T @ T mapped from OpenCV axes (x right,
y down, z forward) to Unreal axes. T itself is the ZED origin seen from the
Plate camera and is not the lens offset.

Usage:
    python3 spatial_alignment/apply_calibration.py --dataset <name> --ue5
    python3 spatial_alignment/apply_calibration.py --dataset <name> --point 0.1 -0.05 1.5
"""

import argparse
import math
import sys

import numpy as np

import calib_common as cc


def fmt_vec(v, digits=6):
    return "(" + ", ".join(f"{x:.{digits}f}" for x in v) + ")"


def euler_xyz_deg(R):
    """Euler angles (X, Y, Z in degrees) with R = Rz(Z) @ Ry(Y) @ Rx(X)."""
    y = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    x = math.atan2(R[2, 1], R[2, 2])
    z = math.atan2(R[1, 0], R[0, 0])
    return math.degrees(x), math.degrees(y), math.degrees(z)


def print_ue5(cal, sensor_width_mm=None):
    rt = cal["runtime"]
    report = None
    try:
        report = cc.load_json(cc.paths(cal["meta"]["dataset"])["validation"])
    except SystemExit:
        pass

    print("\n" + "=" * 64)
    print("  M_ZED_DepthReproject - Custom node inputs")
    print("=" * 64)
    print(f"  Plate_FX  {rt['Plate_FX']:.4f}")
    print(f"  Plate_FY  {rt['Plate_FY']:.4f}")
    print(f"  Plate_CX  {rt['Plate_CX']:.4f}")
    print(f"  Plate_CY  {rt['Plate_CY']:.4f}")
    print(f"  ZED_FX   {rt['ZED_FX']:.4f}")
    print(f"  ZED_FY   {rt['ZED_FY']:.4f}")
    print(f"  ZED_CX   {rt['ZED_CX']:.4f}")
    print(f"  ZED_CY   {rt['ZED_CY']:.4f}")
    print(f"  R_Row0   {fmt_vec(rt['R_Row0'])}")
    print(f"  R_Row1   {fmt_vec(rt['R_Row1'])}")
    print(f"  R_Row2   {fmt_vec(rt['R_Row2'])}")
    print(f"  T_Metres {fmt_vec(rt['T_Metres'])}")
    print(f"  ImageWidth {rt['ImageWidth']}   ImageHeight {rt['ImageHeight']}")
    d = rt.get("Plate_Distortion_k1_k2_p1_p2_k3")
    if d and any(abs(v) > 0 for v in d):
        print(
            f"  Plate camera lens distortion (k1, k2, p1, p2, k3), not used by the pinhole shader: {fmt_vec(d, 5)}"
        )

    # Rotation as Euler angles for ADepthReprojectionActor.ExtrinsicRotation_Degrees,
    # which rebuilds R = Rz(Z) @ Ry(Y) @ Rx(X) from them.
    R = np.array([rt["R_Row0"], rt["R_Row1"], rt["R_Row2"]], dtype=np.float64)
    ex, ey, ez = euler_xyz_deg(R)
    t = rt["T_Metres"]
    print("\n" + "=" * 64)
    print("  ADepthReprojectionActor - Details panel")
    print("=" * 64)
    print("  Sony_FX/FY/CX/CY       = Plate_FX/FY/CX/CY above (the runtime keeps the older names)")
    print("  ZED_FX/FY/CX/CY        = as above")
    print(f"  ExtrinsicRotation_Degrees    X {ex:+.4f}   Y {ey:+.4f}   Z {ez:+.4f}   (Euler, R = Rz Ry Rx)")
    print(f"  ExtrinsicTranslation_Metres  X {t[0]:+.6f}   Y {t[1]:+.6f}   Z {t[2]:+.6f}")

    W, H = rt["ImageWidth"], rt["ImageHeight"]
    fx, fy, cx, cy = rt["Plate_FX"], rt["Plate_FY"], rt["Plate_CX"], rt["Plate_CY"]
    print("\n" + "=" * 64)
    print("  CG cameras (pinhole)")
    print("=" * 64)
    if sensor_width_mm:
        print(
            f"  CineCamera   focal length {fx * sensor_width_mm / W:.3f} mm with filmback "
            f"{sensor_width_mm:.3f} x {sensor_width_mm * H / W:.3f} mm"
        )
    else:
        print(
            "  CineCamera   focal length = fx x sensor width / W, sensor height = width x H / W\n"
            "               (pass --sensor-width-mm to print it for a given filmback)"
        )
    print(f"  SceneCapture2D FOV angle  {math.degrees(2 * math.atan(W / (2 * fx))):.3f} deg")
    print(f"  CG principal-point shift (UV)  {(W / 2 - cx) / W:+.7f}, {(H / 2 - cy) / H:+.7f}")

    loc = rt["lens_offset_location_cm"]
    rot = rt["lens_offset_rotation_deg"]
    print("\n" + "=" * 64)
    print("  BP_TrackerAnchor - Lens Offset")
    print("=" * 64)
    print(
        f"  Location  X {loc['X']:+.3f} cm   Y {loc['Y']:+.3f} cm   Z {loc['Z']:+.3f} cm"
    )
    print(
        f"  Rotation  Pitch {rot['Pitch']:+.3f} deg   Yaw {rot['Yaw']:+.3f} deg   Roll {rot['Roll']:+.3f} deg"
    )
    print(f"  Convention: {rt['lens_offset_convention']}")

    unc = cal.get("uncertainty", {}).get("bootstrap")
    if unc:
        s = unc["translation_std_mm"]
        print(
            f"\n  Uncertainty (bootstrap): T {s[0]:.1f} / {s[1]:.1f} / {s[2]:.1f} mm, R {unc['rotation_std_deg']:.3f} deg"
            f"\n  (pair noise only; intrinsic bias is assessed by the held-out validation)"
        )
    if report:
        print(f"  Validation assessment  : {report['assessment']}")
        scale = report.get("scale_check") or {}
        if scale.get("available"):
            print(
                f"  Scale check            : {scale['verdict']} (ZED depth / board depth "
                f"{scale['depth_ratio_median']:.4f}, board square {scale['board_square_mm']:.2f} mm)"
            )
            if scale["verdict"] != "Consistent":
                print(f"  [WARN] {scale['note']}")
    print(
        "\n  The ZED values are the SDK rectified intrinsics. The plate camera values are the\n"
        "  calibrated camera matrix without lens distortion; the displacement this\n"
        "  omits is reported in spatial_calibration.json (plate_camera_runtime.displacement)\n"
        "  and in error_across_plate_frame.png.\n"
    )
    method = cal.get("meta", {}).get("method", "fixed")
    source = cal.get("plate_camera", {}).get("source")
    print(f"  Extrinsics method: {method}" + (f"; plate intrinsics {source}" if source else "") + "\n")


def main():
    parser = argparse.ArgumentParser(description="Print deployable calibration values.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--ue5", action="store_true", help="Print the Unreal Engine values."
    )
    parser.add_argument(
        "--point",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="ZED-space point in metres.",
    )
    parser.add_argument(
        "--sensor-width-mm",
        type=float,
        default=None,
        help="Filmback width of the Unreal CineCamera, to print its focal length.",
    )
    args = parser.parse_args()

    cal = cc.load_json(cc.paths(args.dataset)["calibration"], "stereo_calibrate.py")
    R = np.asarray(cal["extrinsics"]["rotation_matrix_3x3"])
    T = np.asarray(cal["extrinsics"]["translation_metres"]).reshape(3)

    print(f"\n[INFO] Calibration loaded - dataset: {args.dataset}")
    print(
        f"       Stereo RMS {cal['extrinsics']['stereo_rms_px']:.4f} px "
        f"({cal['meta']['valid_pairs_used']} pairs), ZED intrinsics from {cal['meta']['zed_intrinsics_source']}"
    )

    if args.ue5:
        print_ue5(cal, args.sensor_width_mm)
    if args.point:
        pt = np.array(args.point, dtype=float)
        out = R @ pt + T
        print(f"\n  ZED  (m): X={pt[0]:+.4f}  Y={pt[1]:+.4f}  Z={pt[2]:+.4f}")
        print(f"  Plate (m): X={out[0]:+.4f}  Y={out[1]:+.4f}  Z={out[2]:+.4f}\n")
    if not args.ue5 and not args.point:
        parser.print_help()


if __name__ == "__main__":
    sys.exit(main())
