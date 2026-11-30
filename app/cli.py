"""Command-line options for the edge point extractor."""
import argparse
from pathlib import Path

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
    args = parser.parse_args(argv)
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
    if args.mesh is not None:
        from processing.mesh import mesh
        nodes, tets, _, _ = mesh(result['boundaries'][0]['points'], args.mesh, view=args.view_mesh)
        print(f"Mesh with {len(nodes)} nodes and {len(tets)} tetrahedra saved to {args.mesh.resolve()}")
    return result


if __name__ == '__main__':
    cli()
