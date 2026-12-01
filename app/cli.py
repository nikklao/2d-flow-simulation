"""Command-line options for the edge point extractor."""
import argparse
from pathlib import Path
import sys

from processing.edge_points import DATA_DIR, main


def cli(argv=None):
    """Command-line entry point; Python callers should use main()."""
    parser = argparse.ArgumentParser(description='Extract evenly spaced boundary points from a silhouette image.')
    parser.add_argument('image', type=Path, nargs='?', help='Image path; omit to open the slider GUI.')
    parser.add_argument('--output', type=Path,
                        help='Folder for the results (default: data/<image name>/ in the repository).')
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
    parser.add_argument('--aerof', action='store_true',
                        help='Mesh the outline (to OUTPUT/<image name>.top unless --mesh is given), run AERO-F on it '
                             'in Docker, and merge the results into an Exodus file (project: OUTPUT/aerof/).')
    parser.add_argument('--simulation', choices=['steady', 'unsteady', 'pitching'], default='pitching',
                        help='AERO-F simulation for --aerof: steady, unsteady (fixed body) or pitching (default; '
                             'runs steady first, then pitches from its solution).')
    parser.add_argument('--np', type=int,
                        help='MPI ranks for AERO-F; the mesh is split into as many subdomains (default: as many as the '
                             'CPUs Docker can use, up to 16).')
    parser.add_argument('--native', action='store_true',
                        help='Run AERO-F with the build in ~/frg (~/frg/aero_env.sh) instead of Docker.')
    args = parser.parse_args(argv)
    if args.image is None and args.aerof:
        parser.error('--aerof needs an image.')
    if args.image is None:
        from gui.main_gui import launch_gui
        count = args.count
        if count is None:
            count = 100
        return launch_gui(count=count,
                          output=args.output, foreground=args.foreground,
                          threshold=args.threshold, min_area=args.min_area,
                          include_holes=args.include_holes, trailing_edge=args.trailing_edge)
    if args.output is None:
        args.output = DATA_DIR / args.image.stem
    try:
        result = main(args.image, count=args.count, output=args.output,
                      spacing=args.spacing, foreground=args.foreground,
                      threshold=args.threshold, min_area=args.min_area,
                      include_holes=args.include_holes, trailing_edge=args.trailing_edge)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Found {len(result['boundaries'])} outline(s); placed {result['summary']['total_points']} points.")
    print(f"Results saved to {result['output'].resolve()}")
    if args.aerof and args.mesh is None:
        args.mesh = args.output / f'{args.image.stem}.top'
    if args.mesh is not None:
        from processing.mesh import mesh
        nodes, tets, _, _ = mesh(result['boundaries'][0]['points'], args.mesh, view=args.view_mesh)
        print(f"Mesh with {len(nodes)} nodes and {len(tets)} tetrahedra saved to {args.mesh.resolve()}")
    if args.aerof:
        from processing.aerof import AerofError, print_outputs, run_aerof
        try:
            result['aerof'] = run_aerof(args.mesh, args.output / 'aerof', args.simulation, ranks=args.np,
                                        native=args.native)
        except (AerofError, ValueError, OSError) as error:
            sys.exit(f'error: {error}')
        print_outputs(result['aerof'])
    return result


if __name__ == '__main__':
    cli()
