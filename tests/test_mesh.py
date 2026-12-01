"""Integration tests for Gmsh mesh generation"""
import numpy as np
import pytest

from processing.mesh import mesh


@pytest.fixture(scope='module')
def generated_mesh(tmp_path_factory):
    output = tmp_path_factory.mktemp('mesh') / 'airfoil.top'
    # A closed diamond in image coordinates, starting at its right-hand tip.
    points = np.array([
        [100, 50],
        [50, 40],
        [0, 50],
        [50, 60],
    ], dtype=float)
    nodes, tetrahedra, triangles, body = mesh(
        points, output, radius=4.0, size_far=1.0, thickness=0.1)
    return output, nodes, tetrahedra, triangles, body


def parse_top_sections(path):
    """Read the node block and named element blocks from the generated .top file."""
    lines = path.read_text().splitlines()
    node_header = lines.index('Nodes FluidNodes')
    first_element = next(index for index, line in enumerate(lines)
                         if line.startswith('Elements '))
    nodes = [line.split() for line in lines[node_header + 1:first_element]]

    sections = {}
    index = first_element
    while index < len(lines):
        if not lines[index].startswith('Elements '):
            index += 1
            continue
        name = lines[index].split()[1]
        index += 1
        elements = []
        while index < len(lines) and not lines[index].startswith('Elements '):
            if lines[index].strip():
                elements.append(lines[index].split())
            index += 1
        sections[name] = elements
    return nodes, sections


def test_mesh_returns_normalized_tetrahedral_geometry(generated_mesh):
    _, nodes, tetrahedra, triangles, body = generated_mesh

    assert nodes.ndim == 2 and nodes.shape[1] == 3
    assert tetrahedra.ndim == 2 and tetrahedra.shape[1] == 4
    assert triangles.ndim == 2 and triangles.shape[1] == 3
    assert body.shape == (4, 2)
    assert np.isfinite(nodes).all()
    assert np.isfinite(body).all()
    assert np.ptp(body[:, 0]) == pytest.approx(1.0)
    assert np.min(nodes[:, 2]) == pytest.approx(0.0)
    assert np.max(nodes[:, 2]) == pytest.approx(0.1)
    assert np.all((tetrahedra >= 0) & (tetrahedra < len(nodes)))
    assert np.all((triangles >= 0) & (triangles < len(nodes)))


def test_mesh_tetrahedra_have_positive_volume(generated_mesh):
    _, nodes, tetrahedra, _, _ = generated_mesh
    a, b, c, d = (nodes[tetrahedra[:, index]] for index in range(4))
    six_times_volume = np.einsum(
        'ij,ij->i', np.cross(b - a, c - a), d - a)

    assert len(tetrahedra) > 0
    assert np.all(six_times_volume > 0)


def test_top_file_contains_nodes_tetrahedra_and_boundary_sets(generated_mesh):
    output, nodes, tetrahedra, _, _ = generated_mesh
    file_nodes, sections = parse_top_sections(output)

    assert len(file_nodes) == len(nodes)
    assert len(sections['FluidMesh_0']) == len(tetrahedra)
    expected_boundaries = {
        'SlipFixedSurface_1',
        'StickMovingSurface_2',
        'OutletFixedSurface_3',
        'InletFixedSurface_4',
    }
    assert expected_boundaries <= sections.keys()
    for element in sections['FluidMesh_0']:
        assert len(element) == 6
        assert element[1] == '5'
    for name in expected_boundaries:
        assert sections[name]
        for element in sections[name]:
            assert len(element) == 5
            assert element[1] == '4'


def test_top_file_element_ids_are_unique_and_node_ids_are_valid(generated_mesh):
    output, _, _, _, _ = generated_mesh
    file_nodes, sections = parse_top_sections(output)
    node_count = len(file_nodes)
    all_elements = [element for elements in sections.values() for element in elements]
    element_ids = [int(element[0]) for element in all_elements]

    assert len(element_ids) == len(set(element_ids))
    for element in all_elements:
        for node_id in map(int, element[2:]):
            assert 1 <= node_id <= node_count


def test_top_file_has_no_unused_nodes(generated_mesh):
    # sower (AERO-F preprocessing) hangs or crashes on nodes that no element uses.
    output, _, _, _, _ = generated_mesh
    file_nodes, sections = parse_top_sections(output)
    used = {int(node_id) for elements in sections.values() for element in elements for node_id in element[2:]}
    assert used == set(range(1, len(file_nodes) + 1))


def test_mesh_radius_controls_far_field_extent(generated_mesh):
    _, nodes, _, _, _ = generated_mesh

    # The outer circle is centered at the normalized body's bounding-box center.
    assert np.ptp(nodes[:, 0]) == pytest.approx(8.0, abs=1e-6)
    assert np.ptp(nodes[:, 1]) == pytest.approx(8.0, abs=1e-6)
