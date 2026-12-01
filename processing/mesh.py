"""mesh the points from edge_points() into a one tetrahedron thick AERO-F compatible .top file

the input is an (n, 2) array of outline points from edge_points(), with y increasing downward,
ordered along the outline, with point 0 at the trailing edge (the outline's rightmost point)

conventions and assumptions are listed at the bottom of the file
"""
import gmsh
import numpy as np

def mesh(points, out, radius=20.0, size_far=2.0, thickness=None, view=False):
    """generate a mesh from the extracted curve as a .top file"""
    ########## 1. normalize the outline ##########
    pts = np.asarray(points, float) * [1, -1] # flip image y (increasing down -> increasing up)
    pts = (pts - pts[0]) # shift so that the trailing edge (point 0) is at the origin
    pts = pts / np.ptp(pts[:, 0]) # normalize points so entire extracted curve has length 1
    x, y = pts.T

    # shoelace formula, which is negative if the points are ordered CW
    if 1/2 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) < 0:
        pts = pts[::-1] # make counter-clockwise

    # use the average distance between points as the length in the z direction (if not specified)
    size_wall = np.mean(np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1))
    if thickness is None:
        thickness = size_wall
    cx, cy = (pts.min(0) + pts.max(0)) / 2 # roughly the center of the body

    ########## define geometry in gmsh ##########
    gmsh.initialize(['gmsh', '-noenv']) # does not edit the env path when initializing
    gmsh.option.setNumber("General.Terminal", 0) # no gmsh console output
    geo = gmsh.model.geo
    n = len(pts)

    # add a corresponding point for each extracted point (with target mesh size size_wall)
    p = [geo.addPoint(px, py, 0, size_wall) for px, py in pts]

    # draw a line connecting each point (and the last point to the first)
    body = [geo.addLine(p[i], p[(i + 1) % n]) for i in range(n)]

    # draw fluid domain boundary as a circle centered at the rough center from earlier
    # drawn as 4 arcs because gmsh requires each arc < 180°
    c = geo.addPoint(cx, cy, 0) # center of arcs
    q = [geo.addPoint(cx + dx, cy + dy, 0, size_far) for dx, dy in
         ((radius, 0), (0, radius), (-radius, 0), (0, -radius))] # add north, south, east, and west point
    far = [geo.addCircleArc(q[i], c, q[(i + 1) % 4]) for i in range(4)] # draw an arc between all points

    # define the fluid region as between the large outer circle and extracted curve
    surf = geo.addPlaneSurface([geo.addCurveLoop(far), geo.addCurveLoop(body)])
    geo.synchronize() # send geometry to gmsh's model
        # note: the mesh size at far points is size_far, so elements grow from
        # size_wall at the body to size_far at the outer circle
        # this means the mesh resolution is controlled by the resolution of the extracted curve

    ########## generate 2D triangular mesh ##########
    gmsh.model.mesh.generate(2) # 2 gives 2D, which defaults to triangle elements

    ########## extrude to one layer of tetrahedra ##########
    # extrude the meshed surface by `thickness` in z with as single layer of now 3D elements.
    # recombine=False means gmsh splits each one into 3 tetrahedra, with matching diagonals on
    # shared faces, which is what AERO-F's tetrahedral mesh needs.
    ext = geo.extrude([(2, surf)], 0, 0, thickness, numElements=[1], recombine=False)
    geo.synchronize()
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.renumberNodes() # consistently renumber nodes so that neighboring nodes are close in number

    # extrude() returns the new mesh in the order
    # 1. the top of the surface
    # 2. the volume
    # 3. the side surfaces of the curves
    top, vol, sides = ext[0][1], ext[1][1], [t for d, t in ext[2:] if d == 2]
    far_sides, body_sides = sides[:4], sides[4:] # the first 4 side surfaces are the sides of the 4 arcs

    ########## extract nodes and elements from gmsh ##########
    tags, xyz, _ = gmsh.model.mesh.getNodes() # don't need last output (parametric coords)
    X = np.asarray(xyz).reshape(-1, 3)[np.argsort(tags)] # row i is the node with tag i+1

    def tris(entities):
        """triangles on the gmsh surfaces, stacked"""
        return np.vstack([np.asarray(gmsh.model.mesh.getElements(2, i)[2][0]).reshape(-1, 3) for i in entities]).astype(int) - 1

    T = np.asarray(gmsh.model.mesh.getElements(3, vol)[2][0]).reshape(-1, 4).astype(int) - 1
    zpl, wall, ff = tris([surf, top]), tris(body_sides), tris(far_sides) # boundary triangles by group
    plane = tris([surf]) # z = 0 plane only, for the 2D plot
    if view:
        gmsh.fltk.run()
    gmsh.finalize()

    # keep only the nodes the tetrahedra use, numbered 0..n-1. gmsh also makes nodes of the far-field arcs' centre
    # point (and its extruded copy at z = thickness), which belong to no element; sower hangs or crashes on such nodes
    used = np.unique(T)
    new_id = np.full(len(X), -1)
    new_id[used] = np.arange(len(used))
    X = X[used]
    T, zpl, wall, ff, plane = new_id[T], new_id[zpl], new_id[wall], new_id[ff], new_id[plane]

    # AERO-F requires a positive volume, meaning nodes 1, 2, & 3 are ordered CCW when seen from node 4
    # so swap two nodes where the signed volume (triple product) is negative (using index notation)
    a, b, c, d = (X[T[:, i]] for i in range(4))
    neg = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0 # mask
    T[neg, 2], T[neg, 3] = T[neg, 3], T[neg, 2]

    # create a dictionary to map each tetrahedron face to its tetrahedron (owner)
    # boundary faces can belong to only one tet, so this tells us which side
    # of a boundary triangle the fluid is on (which we'll need for AERO-F conventions)
    owner = {tuple(sorted(t[list(f)])): t for t in T
             for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))} # assigns each face (triangle) as a key with the tetrahedron ID as the value
                                                                    # f = (0,1,2), (0,1,3), ... are all ways to form a triangle (3 pts) from a tetrahedron (4)
                                                                    # we use fancy indexing on each tetrahedron (t) to extract each of its faces using f

    def inward(tri):
        """reorder boundary triangles so their normal points into the fluid (AERO-F convention)."""
        tri = tri.copy() # don't affect the original
        for k, t in enumerate(tri):
            nrm = np.cross(X[t[1]] - X[t[0]], X[t[2]] - X[t[0]])
            # if the normal points away from the owning tet's centroid,
            # it points out of the fluid, so it should be flipped
            if np.dot(nrm, X[t[0]] - X[owner[tuple(sorted(t))]].mean(0)) > 0:
                tri[k, 1], tri[k, 2] = t[2], t[1]
        return tri

    # split the far field by triangle centroid, x > cx (roughly the center) is downstream
    down = X[ff].mean(1)[:, 0] > cx
    sets = [("SlipFixedSurface_1", zpl), ("StickMovingSurface_2", wall),
            ("OutletFixedSurface_3", ff[down]), ("InletFixedSurface_4", ff[~down])]

    ########## write the .top file (AERO-F specific geometry file) #########
    with open(out, "w") as f:
        # nodes, each row is: id, x, y, z
        f.write("Nodes FluidNodes\n")
        for i, (px, py, pz) in enumerate(X, 1):
            f.write(f"{i} {px:.10E} {py:.10E} {pz:.10E}\n")

        # fluid elements, each row is: id, type 5 (tetrahedron, AERO-F convention), 4 node ids
        f.write("Elements FluidMesh_0 using FluidNodes\n")
        e = 0
        for t in T + 1:
            e += 1
            f.write(f"{e} 5 {t[0]} {t[1]} {t[2]} {t[3]}\n")

        # boundary surfaces, one named set each (i.e. z-planes, body, outlet, inlet)
        # each row is: id, type 4 (triangle), 3 node ids (id counter continued from fluid elements)
        for name, tri in sets:
            f.write(f"Elements {name} using FluidNodes\n")
            for t in inward(tri) + 1:
                e += 1
                f.write(f"{e} 4 {t[0]} {t[1]} {t[2]}\n")
    return X, T, plane, pts

"""
Our conventions/assumptions
    • the body is scaled to a unit chord with the trailing edge at the origin,
      so for a tail-right body it spans x in [-1, 0]
    • the mesh itself spans `radius` chords around the body
    • input y coordinates are flipped so y increases upward
    • wall element size = average spacing of the points; z thickness = same
        • this means the mesh resolution is controlled by
          the number of points in the extracted curve
    • the free stream runs in +x, so the inlet is the half of the far-field
      circle with x below the body's center, the outlet the half above

AERO-F conventions (output .top file, taken from reference .top files and documentation)
    • node and element ids start at 1; element ids are unique over the whole
      file (each surface set continues the count after the fluid elements)
    • element type 5 = tetrahedron (4 nodes), type 4 = triangle (3 nodes)
    • boundary triangles must be oriented so their normal points into the fluid
    • SlipFixedSurface_1 = the two z-planes. AERO-F is a 3D code; a mesh one
      element thick with slip walls (no flow through, no viscous stress) on
      both z-faces behaves as a 2D simulation
    • StickMovingSurface_2 = body, no-slip wall. "Moving" is AERO-F's term
      for a surface that can be coupled to a structure; the body does not
      actually move here, but AERO-F only reports forces on Moving surfaces
    • OutletFixedSurface_3 = downstream half of the far-field circle,
      InletFixedSurface_4 = upstream half
"""