"""Command-line options for the edge point extractor."""
import argparse
from pathlib import Path
import json
from processing.edge_points import main
from processing.aerodynamics import detect_stall_angle, postprocess
from processing.geometry import deform_outline

def cli(argv=None):
    """Command-line entry point; Python callers should use main()."""
    parser = argparse.ArgumentParser(description='Extract evenly spaced boundary points from a silhouette image.')
    parser.add_argument('image', type=Path, nargs='?', help='Image path; omit to open the slider GUI.')
    parser.add_argument('--output', type=Path, default=Path('output'))
    density = parser.add_mutually_exclusive_group()
    density.add_argument('--spacing', type=float, default=10, help='Approximate pixel spacing (default: 10).')
    density.add_argument('--count', type=int, help='Exact number of points per outline, at least 3.')
    parser.add_argument('--trailing-edge', choices=['right', 'left', 'up', 'down'],
                        default='right', help='Direction of the trailing tip (default: right); always point 0.')
    parser.add_argument('--foreground', choices=['auto', 'dark', 'light'], default='auto')
    parser.add_argument('--threshold', type=int, choices=range(256), metavar='0..255', help='Override automatic brightness threshold.')
    parser.add_argument('--min-area', type=float, default=25, help='Ignore outlines smaller than this pixel area.')
    parser.add_argument('--include-holes', action='store_true')
    parser.add_argument('--mesh', type=Path, metavar='FILE.top',
                        help='Mesh the largest outline and write an AERO-F compatible .top file.')
    parser.add_argument('--view-mesh', action='store_true', help='Launch gmsh and display the mesh.')
    parser.add_argument('--angle-of-attack', type=float, default=0,
                        help='Rotate the extracted geometry by this many degrees.')
    parser.add_argument('--thickness-scale', type=float, default=1,
                        help='Scale outline thickness relative to its centre, where 1 is unchanged.')
    parser.add_argument('--camber-scale', type=float, default=0,
                        help='Add approximate parabolic camber in normalized image coordinates.')
    parser.add_argument('--postprocess', type=Path, metavar='RESULT',
                        help='Compute pressure lift and drag from a CSV or VTK/Exodus result.')
    parser.add_argument('--reference-pressure', type=float, default=0,
                        help='Reference pressure for force integration (default: 0).')
    parser.add_argument('--reference-area', type=float,
                        help='Optional reference area for reporting force coefficients.')
    parser.add_argument('--report', type=Path, help='Write post-processing metrics as JSON.')
    parser.add_argument('--stall-sweep', type=Path, metavar='ANGLE_LIFT.csv',
                        help='Estimate stall angle from angle/lift CSV rows.')
    args = parser.parse_args(argv)
    if args.stall_sweep is not None:
        try:
            report = detect_stall_angle(args.stall_sweep)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print(f"Report saved to {args.report.resolve()}")
        print(f"Estimated stall angle: {report['stall_angle']:.9g} degrees")
        print(f"Peak lift: {report['peak_lift']:.9g}")
        return report
    if args.postprocess is not None:
        try:
            report = postprocess(
                args.postprocess,
                reference_pressure=args.reference_pressure,
                reference_area=args.reference_area,
                output=args.report)
            from processing.visualization import visualize_result
            visualization_output = (args.report.with_suffix('.png')
                                    if args.report is not None
                                    else Path(args.postprocess).with_suffix('.visualization.png'))
            visualization_output = visualize_result(args.postprocess, visualization_output)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        print(f"Drag (pressure integral in x): {report['drag']:.9g}")
        print(f"Lift (pressure integral in y): {report['lift']:.9g}")
        if args.report is not None:
            print(f"Report saved to {args.report.resolve()}")
        print(f"Visualization saved to {Path(visualization_output).resolve()}")
        return report
    if args.image is None:
        from gui.main_gui import launch_gui
        count = args.count
        if count is None:
            count = 100
        return launch_gui(count=count,
                          output=args.output, foreground=args.foreground,
                          threshold=args.threshold, min_area=args.min_area,
                          include_holes=args.include_holes, trailing_edge=args.trailing_edge)
    try:
        result = main(args.image, count=args.count, output=args.output,
                      spacing=args.spacing, foreground=args.foreground,
                      threshold=args.threshold, min_area=args.min_area,
                      include_holes=args.include_holes, trailing_edge=args.trailing_edge)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Found {len(result['boundaries'])} outline(s); placed {result['summary']['total_points']} points.")
    print(f"Results saved to {result['output'].resolve()}")
    if args.mesh is not None:
        from processing.mesh import mesh
        points = deform_outline(
            result['boundaries'][0]['points'],
            angle_of_attack=args.angle_of_attack,
            thickness_scale=args.thickness_scale,
            camber_scale=args.camber_scale)
        nodes, tets, _, _ = mesh(points, args.mesh, view=args.view_mesh)
        print(f"Mesh with {len(nodes)} nodes and {len(tets)} tetrahedra saved to {args.mesh.resolve()}")
    return result


if __name__ == '__main__':
    cli()
